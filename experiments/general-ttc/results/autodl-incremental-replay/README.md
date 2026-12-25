# AutoDL incremental replay archive

This directory supplements the [14B summaries](../agieval-bbh-full-qwen14b/) in PR #74. It contains no model weights. The two instances were compared by relative path and Git blob ID across selected experiment file types, excluding model, environment, cache and repository copies. No additional unique result was identified on the second instance within that inventory. The compact records omit generation text, per-token logprobs and runtime logs. Keep the original jobs for analyses requiring those fields.

| Qwen2.5-14B-Instruct | Questions | Candidates | dPRM AGPV correct | VersaPRM AGPV correct |
|---|---:|---:|---:|---:|
| AGIEval | 1,865 | 18,650 | 1,330 | 1,314 |
| BBH | 6,511 | 65,110 | 5,313 | 5,294 |

Every (id, index) has both sets of step scores. The verifier checks candidate coverage, AGPV (m=5, gamma=3), total tokens and PRM calls against the sibling summaries when present. These are offline checks, with no GPU required.

## Verification and GPQA recovery

Run from this directory in a checkout with the sibling summary directory. Python 3.8+ uses only the standard library.

    python -B verify.py --out /path/to/new-output

Omit --out for verification only. The default downloads the two base pools, both attempt logs and four incremental score files from the pinned [PR #54 tree](https://github.com/zhaqian21/adaptive-ttc-lab/tree/04b5cd935f8f5c62f801741073eafa54bb1b4b07). For offline use, supply --inputs /path/to/checkout-of-that-commit. The verifier validates input hashes before use.

GPQA records are stored as a merge index to avoid duplicating question text and trajectories already published in PRs #52–54. Apply the last attempt per (model, task_id, cot_id) to the original position. The repair stage replaces 422 Llama and 20 Qwen candidates up to 8,192 tokens. The extension stage replaces another 92 Llama and one Qwen candidate up to 16,384. Each stage checks candidate hashes against both scorers and the ordered per-question digests from the server. Output is repair/ and extension/ with llama-pool.jsonl.gz and qwen-pool.jsonl.gz in each, 198 questions × 10 candidates per file. JSON serialization and gzip headers may differ. For PRM replay, use the base scores and the corresponding score updates from the pinned tree.

## Provenance

- sources.json maps additional files to job paths and lists unchanged script dependencies by commit and repository path. SHA256SUMS covers all other files in this directory.
- pool_builder.py retains the offline export and evaluation functions from the 14B job. Publication and shutdown logic are omitted. jobs/ contains historical scripts and configs with original AutoDL paths. These require the original environment, question manifests and job layout. Do not run launchers for archive verification.
- The MMLU-Pro 1,400 summary is the earlier report with macro metrics and differences calculated from rounded percentages. Use the [published summary](../mmlu-pro-1400-qwen14b/summary.json) for final comparisons. The [pairwise report](../acl-paper-tables/summary_pairwise_1400.json) is identical after JSON parsing and is not copied.
- The GPQA compare_repair.py patch records a difference in generated instructions relative to PR #54. The published instructions remain authoritative.
