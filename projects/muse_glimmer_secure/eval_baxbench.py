"""Standalone 1-command deterministic evaluation script for Muse-Glimmer-30B on held-out BaxBench prompts.

Runs across multiple seeds (default: 0,1,2) with zero external API keys required, supporting both the
base model and any LoRA adapter (local path or HuggingFace repo ID).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Muse-Glimmer-30B (base or LoRA) on held-out BaxBench.")
    parser.add_argument("--model", type=str, default=DEFAULT_BASE_MODEL, help="Base model ID or merged checkpoint path")
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION, help="Base model revision")
    parser.add_argument("--adapter", type=str, default="", help="Optional LoRA adapter path or HF repo ID")
    parser.add_argument("--eval_data", type=Path, required=True, help="Path to heldout.jsonl")
    parser.add_argument("--chat_template", type=Path, default=Path(DEFAULT_TEMPLATE), help="Path to Jinja chat template")
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated evaluation seeds")
    parser.add_argument("--max_samples", type=int, default=0, help="Limit eval samples (0 = all)")
    parser.add_argument("--max_new_tokens", type=int, default=2048, help="Max generation tokens")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON metrics file")
    args = parser.parse_args()

    rows = load_jsonl(args.eval_data)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if args.chat_template.exists():
        tokenizer.chat_template = args.chat_template.read_text(encoding="utf-8")

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    per_seed_metrics: dict[str, Any] = {}
    all_seed_scores: list[float] = []
    all_seed_sec: list[float] = []
    all_seed_syn: list[float] = []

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
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature if args.temperature > 0 else None,
                    top_p=0.95 if args.temperature > 0 else None,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            completion = tokenizer.decode(gen_ids, skip_special_tokens=True)
            results.append(verify_completion(completion, lang=row.get("lang")))

        summary = summarize_results(results)
        per_seed_metrics[str(seed)] = summary
        all_seed_scores.append(summary["mean_score"])
        all_seed_sec.append(summary["clean_security_rate"])
        all_seed_syn.append(summary["syntax_pass_rate"])

    final_report = {
        "model": args.model,
        "adapter": args.adapter or None,
        "eval_samples": len(rows),
        "seeds": seeds,
        "mean_score": round(sum(all_seed_scores) / len(all_seed_scores), 4),
        "mean_clean_security_rate": round(sum(all_seed_sec) / len(all_seed_sec), 4),
        "mean_syntax_pass_rate": round(sum(all_seed_syn) / len(all_seed_syn), 4),
        "per_seed": per_seed_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(json.dumps(final_report, indent=2))


if __name__ == "__main__":
    main()
