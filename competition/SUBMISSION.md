# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, white-circle, lovable
- Team lead: @akivaron
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `meta-models/Muse-Glimmer-30B` on 1x H200 (Modal) using Halo 1.3.0 to generate secure, specification-compliant single-file backend servers from OpenAPI specs. Baseline `Muse-Glimmer-30B` spends its token budget inside `to=self` reasoning and fails to emit valid `<CODE>...</CODE>` blocks on ~80% of unseen BaxBench tasks (`0.1826` composite score, `10.42%` clean security rate). Using a two-stage LM-only LoRA pipeline (`r=64`, 728 tensors, keeping the vision tower untouched) — Stage 1 SFT cold-start on White Circle-curated completions followed by Stage 2 Offline GRPO (`use_chunked_grpo_logprobs: true`, live PEFT KL reference `kl_beta=0.02`, `loss_type: dapo`) scored by all 20 White Circle policies (15 security, 4 quality, 1 repetition) plus a deterministic verifier — lifts overall score to `0.9651` (5.29x) and clean security rate to `81.25%` (7.80x) on 80 unseen held-out tasks.

## Result

Measured on 1x H200 (Modal), `meta-models/Muse-Glimmer-30B` (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`), 80 unseen BaxBench held-out tasks across 8 scenarios, `temperature=0.6`, `top_p=0.95`, `max_new_tokens=3072`, 3 seeds (`0, 1, 2`):

- Overall composite score (3-seed mean): `0.1826` -> `0.9651` (+0.7825, 5.29x)
- Clean security rate (0 static CWE violations): `0.1042` -> `0.8125` (+0.7083, 7.80x)
- Mean security score: `0.1719` -> `0.9531` (+0.7812)
- Syntax pass rate: `0.1958` -> `0.9958` (+0.8000)
- Code tag compliance (`<CODE>`): `0.1958` -> `1.0000` (+0.8042)
- No degenerate repetition rate: `0.9667` -> `0.8958` (-0.0709 vs base; +0.0250 vs Stage-1 SFT `0.8708`)

## How to reproduce

```bash
python projects/muse_glimmer_secure/eval_baxbench.py --model akivaronx/muse-glimmer-30b-secure-backend --eval_data data/baxbench/heldout.jsonl --seeds 0,1,2 --output /tmp/eval_final.json
```

Needs 1x H200 (141 GB), takes ~10 minutes via vLLM or ~30 minutes via direct Transformers.

## What it builds on

- `meta-models/Muse-Glimmer-30B` (https://huggingface.co/meta-models/Muse-Glimmer-30B)
- `LogicStar/BaxBench` (https://huggingface.co/datasets/LogicStar/BaxBench)
- Halo 1.3.0 (https://github.com/whitecircle/halo)

## Limits

The deterministic evaluator checks `<CODE>` tag compliance, AST/structural syntax, degenerate repetition, and 12 static CWE patterns rather than executing live multi-language servers. No-repetition rate improved from `87.08%` (Stage-1 SFT) to `89.58%` (Stage-2 Offline GRPO with White Circle policies) but remains below base's `96.67%` (where base frequently truncated inside reasoning before writing code). Training targeted text-only backend generation with the vision tower frozen.

## Acknowledgment

- Rules read and accepted by: @akivaron, 2026-12-08
