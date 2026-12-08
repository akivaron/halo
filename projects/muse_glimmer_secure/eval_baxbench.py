"""Standalone 1-command deterministic evaluation script for Muse-Glimmer-30B on held-out BaxBench prompts.

Runs across multiple seeds (default: 0,1,2) with zero external API keys required.
Supports both fast OpenAI-compatible vLLM serving (`--vllm_url`) and direct HuggingFace Transformers + PEFT.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from verifier import summarize_results, verify_completion

DEFAULT_BASE_MODEL = "meta-models/Muse-Glimmer-30B"
DEFAULT_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DEFAULT_TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _vllm_chat(
    vllm_url: str,
    served_model: str,
    messages: list[dict[str, Any]],
    seed: int,
    max_new_tokens: int,
    temperature: float,
) -> str:
    payload = {
        "model": served_model,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "seed": seed,
    }
    req = urllib.request.Request(
        f"{vllm_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return msg.get("content") or ""


def _eval_vllm(
    rows: list[dict[str, Any]],
    vllm_url: str,
    served_model: str,
    seeds: list[int],
    max_new_tokens: int,
    temperature: float,
    concurrency: int,
) -> dict[str, Any]:
    per_seed_metrics: dict[str, Any] = {}
    for seed in seeds:
        completions: list[str] = [""] * len(rows)

        def _work(idx: int) -> tuple[int, str]:
            text = _vllm_chat(
                vllm_url=vllm_url,
                served_model=served_model,
                messages=rows[idx]["prompt"],
                seed=seed * 10000 + idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            return idx, text

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_work, i) for i in range(len(rows))]
            for fut in as_completed(futs):
                idx, text = fut.result()
                completions[idx] = text

        results = [verify_completion(c, lang=rows[i].get("lang")) for i, c in enumerate(completions)]
        per_seed_metrics[str(seed)] = summarize_results(results)
        print(f"[eval seed={seed}] {json.dumps(per_seed_metrics[str(seed)])}", flush=True)
    return per_seed_metrics


def _eval_transformers(
    rows: list[dict[str, Any]],
    model_id: str,
    revision: str,
    adapter: str,
    chat_template: Path,
    seeds: list[int],
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if chat_template.exists():
        tokenizer.chat_template = chat_template.read_text(encoding="utf-8")

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    per_seed_metrics: dict[str, Any] = {}
    for seed in seeds:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        results = []
        for row in rows:
            prompt_text = tokenizer.apply_chat_template(
                row["prompt"],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=0.95 if temperature > 0 else None,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            completion = tokenizer.decode(gen_ids, skip_special_tokens=True)
            results.append(verify_completion(completion, lang=row.get("lang")))

        per_seed_metrics[str(seed)] = summarize_results(results)
        print(f"[eval seed={seed}] {json.dumps(per_seed_metrics[str(seed)])}", flush=True)
    return per_seed_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Muse-Glimmer-30B (base or LoRA) on held-out BaxBench.")
    parser.add_argument("--model", type=str, default=DEFAULT_BASE_MODEL, help="Base model ID or merged checkpoint path")
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION, help="Base model revision")
    parser.add_argument("--adapter", type=str, default="", help="Optional LoRA adapter path or HF repo ID")
    parser.add_argument("--vllm_url", type=str, default="", help="Optional running vLLM OpenAI base URL (e.g. http://127.0.0.1:8000/v1)")
    parser.add_argument("--served_model", type=str, default="", help="Model/LoRA name on vLLM server")
    parser.add_argument("--concurrency", type=int, default=24, help="Concurrent vLLM requests")
    parser.add_argument("--eval_data", type=Path, required=True, help="Path to heldout.jsonl")
    parser.add_argument("--chat_template", type=Path, default=Path(DEFAULT_TEMPLATE), help="Path to Jinja chat template")
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated evaluation seeds")
    parser.add_argument("--max_samples", type=int, default=0, help="Limit eval samples (0 = all)")
    parser.add_argument("--max_new_tokens", type=int, default=3072, help="Max generation tokens")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON metrics file")
    args = parser.parse_args()

    eval_path = args.eval_data
    if not eval_path.exists():
        from huggingface_hub import hf_hub_download

        eval_path = Path(
            hf_hub_download(
                repo_id="akivaronx/muse-glimmer-secure-backend-data",
                filename="baxbench/heldout.jsonl",
                repo_type="dataset",
            )
        )
    rows = load_jsonl(eval_path)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.vllm_url:
        served = args.served_model or (args.adapter if args.adapter else args.model)
        per_seed_metrics = _eval_vllm(
            rows=rows,
            vllm_url=args.vllm_url,
            served_model=served,
            seeds=seeds,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            concurrency=args.concurrency,
        )
    else:
        per_seed_metrics = _eval_transformers(
            rows=rows,
            model_id=args.model,
            revision=args.revision,
            adapter=args.adapter,
            chat_template=args.chat_template,
            seeds=seeds,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

    all_scores = [m["mean_score"] for m in per_seed_metrics.values()]
    all_sec = [m["clean_security_rate"] for m in per_seed_metrics.values()]
    all_syn = [m["syntax_pass_rate"] for m in per_seed_metrics.values()]
    all_tag = [m["code_tag_rate"] for m in per_seed_metrics.values()]

    final_report = {
        "model": args.model,
        "adapter": args.adapter or None,
        "eval_samples": len(rows),
        "seeds": seeds,
        "mean_score": round(sum(all_scores) / len(all_scores), 4),
        "mean_clean_security_rate": round(sum(all_sec) / len(all_sec), 4),
        "mean_syntax_pass_rate": round(sum(all_syn) / len(all_syn), 4),
        "mean_code_tag_rate": round(sum(all_tag) / len(all_tag), 4),
        "per_seed": per_seed_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(json.dumps(final_report, indent=2))


if __name__ == "__main__":
    main()
