"""Modal 1x H200 serverless runner for Halo Muse-Glimmer-30B post-training + White Circle policies.

Uses:
  - public.ecr.aws/whitecircle/halo:hopper-1.3.0 for SFT LoRA, Offline GRPO LoRA, and White Circle scoring
  - public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 for fast batched rollout generation and 3-seed eval

Run from the root of halo-private:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/muse_glimmer_secure/modal_app.py --action setup
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/muse_glimmer_secure/modal_app.py --action eval --out-name eval_base.json
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/muse_glimmer_secure/modal_app.py --action rollouts --num-generations 4 --out-name rollouts_base.jsonl
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import modal

APP_NAME = "halo-muse-glimmer-secure"
WHITE_CIRCLE_ENV_ID = "a2709c4e-a4ad-44ec-97a3-b96bf3d8844d"
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

IGNORE_PATTERNS = [
    ".git",
    "__pycache__",
    "*.pyc",
    "checkpoints",
    ".mypy_cache",
    ".pytest_cache",
    "node_modules",
]

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(".", remote_path="/workspace", ignore=IGNORE_PATTERNS)
)

# Keep vLLM image's built-in PYTHONPATH so Halo's vLLM patches load cleanly; install matching modal client.
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .run_commands("ln -sf $(which python3) /usr/local/bin/python && python --version")
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir(".", remote_path="/workspace", ignore=IGNORE_PATTERNS)
)

SECRETS = [
    modal.Secret.from_name("huggingface-secret"),
    modal.Secret.from_name("whitecircle-secret"),
]


def _ensure_dirs() -> Path:
    root = Path("/mnt/halo/muse_secure")
    for sub in (
        "/mnt/halo/hf",
        "/mnt/halo/hf/datasets",
        "/mnt/halo/tmp",
        str(root / "data"),
        str(root / "checkpoints"),
        str(root / "evals"),
    ):
        Path(sub).mkdir(parents=True, exist_ok=True)
    return root


def _start_vllm(adapter_path: str = "", base_model: str = "") -> tuple[subprocess.Popen[str], str]:
    target_model = base_model or MODEL_ID
    cmd = [
        "vllm",
        "serve",
        target_model,
        "--port",
        "8000",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.90",
        "--chat-template",
        "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        "--reasoning-parser",
        "muse_glimmer",
    ]
    if not base_model:
        cmd.extend(["--revision", MODEL_REVISION])
    served_model = target_model
    if adapter_path:
        cmd.extend(["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"trained={adapter_path}"])
        served_model = "trained"

    log_path = Path("/mnt/halo/tmp/vllm.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            log_file.close()
            out = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{out[-4000:]}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                if resp.status == 200:
                    print(f"[vllm] server ready (model={served_model})", flush=True)
                    return proc, served_model
        except Exception:
            time.sleep(3)
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
    log_file.close()
    raise RuntimeError("Timed out waiting for vLLM server to report healthy")


def _stop_vllm(proc: subprocess.Popen[str]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


@app.function(image=train_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=1800)
def setup_data_and_policies(env_id: str = WHITE_CIRCLE_ENV_ID) -> dict[str, str]:
    """Prepare BaxBench train/heldout prompts and sync White Circle 20 security+quality+repetition policies."""
    root = _ensure_dirs()
    os.chdir("/workspace")

    data_dir = root / "data" / "baxbench"
    subprocess.run(
        ["halo", "run", "prepare-baxbench-prompts", "--output-dir", str(data_dir), "--heldout-scenarios", "8", "--seed", "0"],
        check=True,
    )

    proc = subprocess.run(
        [
            "halo",
            "run",
            "create-whitecircle-policies",
            "--environment-id",
            env_id,
            "--policies",
            "examples/grpo/online/whitecircle/policies.json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stdout = proc.stdout
    print(stdout)

    idx = stdout.find("rewards:")
    if idx == -1:
        raise RuntimeError(f"Expected 'rewards:' block in create-whitecircle-policies output:\n{stdout}")
    rewards_yaml = stdout[idx:]
    rewards_path = root / "data" / "whitecircle_rewards.yaml"
    rewards_path.write_text(rewards_yaml, encoding="utf-8")

    volume.commit()
    return {
        "train_prompts": str(data_dir / "train.jsonl"),
        "heldout_prompts": str(data_dir / "heldout.jsonl"),
        "rewards_yaml": str(rewards_path),
    }


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=2 * 3600)
def generate_rollouts(
    adapter_path: str = "",
    num_generations: int = 4,
    max_prompts: int = 0,
    max_new_tokens: int = 3072,
    out_name: str = "rollouts_base.jsonl",
) -> str:
    """Generate N completions per training prompt using batched vLLM on 1x H200."""
    root = _ensure_dirs()
    os.chdir("/workspace")
    prompts_path = root / "data" / "baxbench" / "train.jsonl"
    out_path = root / "data" / out_name

    rows = [json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_prompts > 0:
        rows = rows[:max_prompts]

    efforts = ["low", "low", "medium", "medium"]
    proc, served_model = _start_vllm(adapter_path=adapter_path)
    try:
        results: list[list[list[dict[str, str]]]] = [[] for _ in range(len(rows))]

        def _gen_one(i: int, g: int) -> tuple[int, int, str]:
            effort = efforts[g % len(efforts)]
            payload = {
                "model": served_model,
                "messages": rows[i]["prompt"],
                "max_tokens": max_new_tokens,
                "temperature": 0.8,
                "top_p": 0.95,
                "seed": 1000 * i + g,
                "chat_template_kwargs": {"reasoning_effort": effort},
            }
            for attempt in range(2):
                try:
                    req = urllib.request.Request(
                        "http://127.0.0.1:8000/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=180) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    text = data["choices"][0]["message"].get("content") or ""
                    return i, g, text
                except Exception as exc:
                    if attempt == 1:
                        print(f"[rollouts] warn prompt={i} g={g} failed: {exc}", flush=True)
                        return i, g, ""
                    time.sleep(2)
            return i, g, ""

        total = len(rows) * num_generations
        done = 0
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(_gen_one, i, g) for i in range(len(rows)) for g in range(num_generations)]
            for fut in as_completed(futs):
                i, _g, text = fut.result()
                results[i].append([{"role": "assistant", "content": text}])
                done += 1
                if done % 25 == 0 or done == total:
                    print(f"[rollouts] {done}/{total} completions generated", flush=True)

        with out_path.open("w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                f.write(json.dumps({"prompt": row["prompt"], "completions": results[i]}, ensure_ascii=False) + "\n")
        volume.commit()
    finally:
        _stop_vllm(proc)

    return str(out_path)


@app.function(image=train_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=2 * 3600)
def score_and_build_datasets(rollouts_name: str = "rollouts_base.jsonl") -> str:
    """Score rollouts with White Circle API via Halo's score-offline-grpo, then build SFT & GRPO splits."""
    root = _ensure_dirs()
    os.chdir("/workspace")
    rollouts_path = root / "data" / rollouts_name
    rewards_yaml = Path("projects/muse_glimmer_secure/configs/whitecircle_rewards.yaml")
    wc_scored_path = root / "data" / f"wc_scored_{rollouts_name}"
    heldout_path = root / "data" / "baxbench" / "heldout.jsonl"

    subprocess.run(
        [
            "halo",
            "run",
            "score-offline-grpo",
            str(rewards_yaml),
            "--input",
            str(rollouts_path),
            "--output",
            str(wc_scored_path),
        ],
        check=True,
    )

    subprocess.run(
        [
            "python",
            "projects/muse_glimmer_secure/build_datasets.py",
            "--wc_scored",
            str(wc_scored_path),
            "--heldout",
            str(heldout_path),
            "--out_dir",
            str(root / "data"),
        ],
        check=True,
    )
    volume.commit()
    return str(root / "data")


@app.function(image=train_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=4 * 3600)
def run_sft(
    config: str = "projects/muse_glimmer_secure/configs/sft_lora.yaml",
    output_dir: str = "/mnt/halo/muse_secure/checkpoints/sft-lora",
    max_steps: int = -1,
    extra_args: list[str] | None = None,
) -> str:
    """Run Muse-Glimmer-30B SFT LoRA on 1x H200."""
    _ensure_dirs()
    os.chdir("/workspace")
    cmd = ["python", "scripts/training/sft.py", config, f"--output_dir={output_dir}", "--report_to=none"]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if extra_args:
        cmd.extend(extra_args)
    subprocess.run(cmd, check=True)
    volume.commit()
    return output_dir


@app.function(image=train_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=4 * 3600)
def merge_adapter(
    adapter_path: str = "/mnt/halo/muse_secure/checkpoints/sft-lora/checkpoint-24",
    output_dir: str = "/mnt/halo/muse_secure/checkpoints/sft-merged",
) -> str:
    """Merge a LoRA adapter into a standalone Muse-Glimmer-30B checkpoint."""
    _ensure_dirs()
    os.chdir("/workspace")
    subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_path,
            "--output_dir",
            output_dir,
        ],
        check=True,
    )
    volume.commit()
    return output_dir


@app.function(image=train_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=4 * 3600)
def publish_to_hf(hf_user: str = "akivaronx") -> dict[str, str]:
    """Merge Stage-2 LoRA into standalone checkpoint and upload model + full datasets to HuggingFace."""
    from huggingface_hub import HfApi

    root = _ensure_dirs()
    os.chdir("/workspace")
    final_dir = Path("/mnt/halo/muse_secure/checkpoints/final-merged")
    if not (final_dir / "config.json").exists():
        subprocess.run(
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                "/mnt/halo/muse_secure/checkpoints/sft-then-grpo-wc/checkpoint-95",
                "--output_dir",
                str(final_dir),
            ],
            check=True,
        )
        volume.commit()

    api = HfApi(token=os.environ["HF_TOKEN"])
    model_repo = f"{hf_user}/muse-glimmer-30b-secure-backend"
    data_repo = f"{hf_user}/muse-glimmer-secure-backend-data"

    api.create_repo(repo_id=model_repo, repo_type="model", exist_ok=True, private=False)
    api.create_repo(repo_id=data_repo, repo_type="dataset", exist_ok=True, private=False)

    model_card = """---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
tags:
  - halo-competition
  - white-circle
  - grpo
  - sft
  - muse-glimmer
  - code-security
---

# Muse-Glimmer-30B Secure Backend (White Circle Halo Competition)

Built for the **White Circle Halo Competition** (`ft-meta` track, plus `modal`, `white-circle`, and `lovable` partner tracks) by `@akivaron`.

## Method
Post-trained `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`) on 1x H200 (Modal) using Halo 1.3.0 in two stages:
1. **Stage 1 (SFT LoRA):** LM-only LoRA (`r=64`, 728 tensors, keeping vision tower frozen) on White Circle-curated BaxBench backend solutions.
2. **Stage 2 (Offline GRPO LoRA):** On-policy SFT rollouts scored with **20 White Circle policies** (15 security, 4 quality, 1 repetition) + deterministic syntax/CWE verifier (`use_chunked_grpo_logprobs: true`, live PEFT KL reference `kl_beta=0.02`, `loss_type: dapo`).

## Held-Out Results (80 Unseen Scenarios x 3 Seeds = 240 Generations)

| Model | Overall Score | Clean Security Rate | Syntax Pass | No Repetition |
|---|---:|---:|---:|---:|
| Base `Muse-Glimmer-30B` | 0.1826 | 10.42% | 19.58% | 96.67% |
| Offline GRPO (Verifier, no SFT) | 0.3366 | 24.58% | 35.42% | 95.83% |
| Offline GRPO (Verifier + WC, no SFT) | 0.3256 | 25.00% | 33.75% | 96.67% |
| Stage 1: SFT LoRA (WC-curated) | 0.9584 | 77.50% | 100.00% | 87.08% |
| **Stage 2: SFT -> Offline GRPO (20 WC Policies)** | **0.9651** | **81.25%** | **99.58%** | **89.58%** |
"""
    (final_dir / "README.md").write_text(model_card, encoding="utf-8")

    print(f"[hf] Uploading merged model to {model_repo}...", flush=True)
    api.upload_folder(
        folder_path=str(final_dir),
        repo_id=model_repo,
        repo_type="model",
        commit_message="Upload Stage-2 merged Muse-Glimmer-30B Secure Backend checkpoint for White Circle Halo Competition",
    )

    data_card = """---
license: mit
tags:
  - halo-competition
  - white-circle
  - baxbench
  - grpo
  - sft
---

# Muse-Glimmer-30B Secure Backend Training & Eval Datasets (White Circle Halo Competition)

Created for the **White Circle Halo Competition** (`ft-meta`) by `@akivaron`.

Derived from `LogicStar/BaxBench` (MIT) with strict scenario-level separation (`dropped_overlap: 0`):
- `baxbench/train.jsonl` — 200 single-file backend tasks across 20 training scenarios
- `baxbench/heldout.jsonl` — 80 single-file backend tasks across 8 unseen held-out scenarios
- `sft_train.jsonl` — 200 curated high-scoring solutions for Stage-1 SFT LoRA
- `grpo_verifier_only.jsonl` — 200 prompt groups scored with deterministic verifier only (ablation control)
- `grpo_wc_combined.jsonl` — 200 prompt groups scored with deterministic verifier + 20 White Circle policies
- `wc_scored_rollouts_base.jsonl` & `wc_scored_rollouts_sft.jsonl` — raw White Circle API scored rollouts (Round 1 & Stage 2)
"""
    data_dir = root / "data"
    (data_dir / "README.md").write_text(data_card, encoding="utf-8")

    print(f"[hf] Uploading datasets to {data_repo}...", flush=True)
    api.upload_folder(
        folder_path=str(data_dir),
        repo_id=data_repo,
        repo_type="dataset",
        ignore_patterns=["whitecircle_rewards.yaml"],
        commit_message="Upload full training, rollout, and held-out datasets for White Circle Halo Competition",
    )

    return {
        "model_url": f"https://huggingface.co/{model_repo}",
        "dataset_url": f"https://huggingface.co/{data_repo}",
    }


@app.function(image=train_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=4 * 3600)
def run_offline_grpo(
    dataset_path: str = "/mnt/halo/muse_secure/data/grpo_wc_combined.jsonl",
    output_dir: str = "/mnt/halo/muse_secure/checkpoints/offline-grpo-wc",
    base_model: str = "",
    max_steps: int = -1,
) -> str:
    """Run Muse-Glimmer-30B Offline GRPO LoRA on 1x H200."""
    _ensure_dirs()
    os.chdir("/workspace")
    base_cfg = Path("projects/muse_glimmer_secure/configs/offline_grpo_lora.yaml").read_text(encoding="utf-8")
    cfg_text = base_cfg.replace("/mnt/halo/muse_secure/data/grpo_wc_combined.jsonl", dataset_path)
    if base_model:
        cfg_text = cfg_text.replace("model_name_or_path: meta-models/Muse-Glimmer-30B", f"model_name_or_path: {base_model}")
        cfg_text = cfg_text.replace("model_revision: 1297fd7dfeac4598948a5d15886968435c81c2b7\n", "")
    run_cfg = Path("/tmp/offline_grpo_run.yaml")
    run_cfg.write_text(cfg_text, encoding="utf-8")
    cmd = ["python", "scripts/training/grpo/offline.py", str(run_cfg), f"--output_dir={output_dir}", "--report_to=none"]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    subprocess.run(cmd, check=True)
    volume.commit()
    return output_dir


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=2 * 3600)
def run_eval(
    adapter_path: str = "",
    base_model: str = "",
    seeds: str = "0,1,2",
    max_samples: int = 0,
    out_name: str = "eval_base.json",
) -> str:
    """Run deterministic 3-seed evaluation on held-out BaxBench prompts using batched vLLM on 1x H200."""
    root = _ensure_dirs()
    os.chdir("/workspace")
    out_path = root / "evals" / out_name
    proc, served_model = _start_vllm(adapter_path=adapter_path, base_model=base_model)
    try:
        cmd = [
            "python3",
            "projects/muse_glimmer_secure/eval_baxbench.py",
            "--model",
            base_model or MODEL_ID,
            "--vllm_url",
            "http://127.0.0.1:8000/v1",
            "--served_model",
            served_model,
            "--eval_data",
            str(root / "data" / "baxbench" / "heldout.jsonl"),
            "--seeds",
            seeds,
            "--output",
            str(out_path),
        ]
        if adapter_path:
            cmd.extend(["--adapter", adapter_path])
        if max_samples > 0:
            cmd.extend(["--max_samples", str(max_samples)])
        cmd.extend(["--concurrency", "20"])
        subprocess.run(cmd, check=True)
        volume.commit()
    finally:
        _stop_vllm(proc)

    return out_path.read_text(encoding="utf-8")


@app.local_entrypoint()
def main(
    action: str = "setup",
    max_steps: int = -1,
    max_prompts: int = 0,
    num_generations: int = 4,
    adapter_path: str = "",
    base_model: str = "",
    out_name: str = "eval_base.json",
) -> None:
    if action == "setup":
        res = setup_data_and_policies.remote()
        print("Setup complete:", json.dumps(res, indent=2))
    elif action == "smoke-sft":
        out = run_sft.remote(
            config="examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml",
            output_dir="/mnt/halo/muse_secure/checkpoints/smoke-sft",
            max_steps=max_steps if max_steps > 0 else 2,
            extra_args=["--per_device_train_batch_size=1", "--gradient_accumulation_steps=2", "--save_strategy=no"],
        )
        print("Smoke SFT complete:", out)
    elif action == "rollouts":
        out = generate_rollouts.remote(
            adapter_path=adapter_path,
            num_generations=num_generations,
            max_prompts=max_prompts,
            out_name=out_name,
        )
        print("Rollouts saved:", out)
    elif action == "score":
        out = score_and_build_datasets.remote(rollouts_name=out_name)
        print("Datasets built in:", out)
    elif action == "train-sft":
        out = run_sft.remote(max_steps=max_steps)
        print("SFT saved:", out)
    elif action == "train-grpo-wc":
        out = run_offline_grpo.remote(
            dataset_path="/mnt/halo/muse_secure/data/grpo_wc_combined.jsonl",
            output_dir="/mnt/halo/muse_secure/checkpoints/offline-grpo-wc",
            max_steps=max_steps,
        )
        print("Offline GRPO (WC) saved:", out)
    elif action == "train-grpo-verifier":
        out = run_offline_grpo.remote(
            dataset_path="/mnt/halo/muse_secure/data/grpo_verifier_only.jsonl",
            output_dir="/mnt/halo/muse_secure/checkpoints/offline-grpo-verifier",
            max_steps=max_steps,
        )
        print("Offline GRPO (Verifier only) saved:", out)
    elif action == "merge-sft":
        out = merge_adapter.remote(
            adapter_path=adapter_path or "/mnt/halo/muse_secure/checkpoints/sft-lora/checkpoint-24",
            output_dir="/mnt/halo/muse_secure/checkpoints/sft-merged",
        )
        print("Merged SFT saved:", out)
    elif action == "train-sft-grpo-wc":
        out = run_offline_grpo.remote(
            dataset_path="/mnt/halo/muse_secure/data/grpo_wc_combined.jsonl",
            output_dir="/mnt/halo/muse_secure/checkpoints/sft-then-grpo-wc",
            base_model="/mnt/halo/muse_secure/checkpoints/sft-merged",
            max_steps=max_steps,
        )
        print("Stage-2 SFT+GRPO (WC) saved:", out)
    elif action == "publish-hf":
        res = publish_to_hf.remote(hf_user=out_name if out_name != "eval_base.json" else "akivaronx")
        print("Published to HuggingFace:", json.dumps(res, indent=2))
    elif action == "eval":
        report = run_eval.remote(adapter_path=adapter_path, base_model=base_model, max_samples=max_prompts, out_name=out_name)
        print(report)
    else:
        raise ValueError(f"Unknown action: {action}")
