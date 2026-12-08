"""Build SFT and Offline GRPO datasets from scored rollouts with strict held-out dedup check."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from verifier import verify_completion


def _prompt_hash(prompt: list[dict[str, Any]]) -> str:
    canonical = json.dumps(prompt, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SFT and Offline GRPO datasets with dedup check.")
    parser.add_argument("--wc_scored", type=Path, required=True, help="JSONL output from halo run score-offline-grpo")
    parser.add_argument("--heldout", type=Path, required=True, help="Held-out eval JSONL for zero-overlap check")
    parser.add_argument("--out_dir", type=Path, required=True, help="Directory to write sft + grpo JSONL files")
    parser.add_argument("--wc_weight", type=float, default=0.6, help="Weight for normalized White Circle score")
    parser.add_argument("--verifier_weight", type=float, default=0.4, help="Weight for deterministic verifier score")
    parser.add_argument("--sft_min_score", type=float, default=0.75, help="Minimum combined score to include in SFT")
    args = parser.parse_args()

    heldout_rows = _load_jsonl(args.heldout)
    heldout_hashes = {_prompt_hash(r["prompt"]) for r in heldout_rows}

    wc_rows = _load_jsonl(args.wc_scored)
    sft_rows: list[dict[str, Any]] = []
    grpo_verifier_rows: list[dict[str, Any]] = []
    grpo_combined_rows: list[dict[str, Any]] = []
    dropped_overlap = 0

    for row in wc_rows:
        prompt = row["prompt"]
        if _prompt_hash(prompt) in heldout_hashes:
            dropped_overlap += 1
            continue

        completions = row["completions"]
        wc_rewards = row["rewards"]
        if len(completions) < 2 or len(completions) != len(wc_rewards):
            continue

        # Normalize White Circle sum (security weight 1.0 + quality 0.5 + repetition 1.0 => max 2.5) to [0, 1]
        max_wc = max(2.5, max(wc_rewards))
        norm_wc = [max(0.0, min(1.0, float(r) / max_wc)) for r in wc_rewards]

        ver_scores = []
        for comp in completions:
            text = comp[-1]["content"] if comp else ""
            ver_scores.append(verify_completion(text).score)

        combined = [
            round(args.wc_weight * w + args.verifier_weight * v, 4)
            for w, v in zip(norm_wc, ver_scores, strict=True)
        ]

        grpo_verifier_rows.append({"prompt": prompt, "completions": completions, "rewards": ver_scores})
        grpo_combined_rows.append({"prompt": prompt, "completions": completions, "rewards": combined})

        # Select best verified completion per prompt for SFT cold-start
        best_idx = max(range(len(combined)), key=lambda i: combined[i])
        if combined[best_idx] >= args.sft_min_score:
            sft_rows.append({"messages": [*prompt, *completions[best_idx]]})

    _write_jsonl(args.out_dir / "sft_train.jsonl", sft_rows)
    _write_jsonl(args.out_dir / "grpo_verifier_only.jsonl", grpo_verifier_rows)
    _write_jsonl(args.out_dir / "grpo_wc_combined.jsonl", grpo_combined_rows)

    summary = {
        "input_rows": len(wc_rows),
        "heldout_rows": len(heldout_rows),
        "dropped_overlap": dropped_overlap,
        "sft_rows": len(sft_rows),
        "grpo_verifier_only_rows": len(grpo_verifier_rows),
        "grpo_wc_combined_rows": len(grpo_combined_rows),
    }
    print(json.dumps(summary, indent=2))
    assert dropped_overlap == 0, f"Found {dropped_overlap} overlapping prompts with held-out set!"


if __name__ == "__main__":
    main()
