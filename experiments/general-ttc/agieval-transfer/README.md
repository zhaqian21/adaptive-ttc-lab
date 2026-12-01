# AGIEval v1.1 transfer with a frozen ReASC gate

Each question uses one ten-candidate Qwen pool and one ten-candidate Llama pool. Both PRMs score both pools with the historical step parser and scorer classes. The primary evaluation compares weighted ReASC 5→10, five-way answer agreement, fixed K=10 and a budget-matched mixture of adjacent fixed K values. PR #68 supplies the frozen weighted-gate settings. PR #64 supplies the single-response threshold for pure ReASC.

## Reproduction

1. Obtain the five immutable AGIEval JSONL files named in `freeze_agieval.py` and the original frozen MMLU-Pro test Parquet. Run `freeze_agieval.py --source INPUT --mmlu PARQUET --output JOB`. The manifest records any normalized exact, option-aligned or near-duplicate exclusion.
2. Keep an immutable `config.json` in that job directory with the question hash, candidate budget, seed, generation settings, and verified paths for the two generators and two PRMs. The job also takes the source metadata from PR #68 as `reasc-frozen.json` and PR #64 as `reasc-frozen-64.json`.
3. Use the historical `inference.py`, `prepare.py`, `serve_dprm.py` and `serve_prm.py` in the job's `framework` directory. The CPU replay uses the shared modules under `experiments/general-ttc/mmlu-full-e2`.
4. `host.sh JOB` runs generation for both models, scoring for both PRMs, offline replay and publication in order on the AutoDL installation. It uses a process lock and commits each completed shard atomically. Run it again with the same inputs to resume a failed or interrupted job.

The original textual trajectories and per-position raw token distributions are archived on the server. The result PR includes compact candidate pools, full step scores, confidence values, per-question outcomes, actual token and call counts, and checksums indexing the raw archive. The pure and hybrid ReASC replays share raw generation probabilities. The runtime verifies candidate order, original score-step alignment and a decode versus teacher-forced confidence probe before using the production pool.

The scorer benchmarks length-sorted PRM batches against the original individual scorer on archived trajectories across both generators. It requires the same input token counts and step counts, bounds the step-score deviations, and selects the fastest qualifying profile. Completed shards are reused. The results record the selected batch profile and the backend used by newly scored candidates.

Run `replay.py --job JOB --compact RESULTS --output ANOTHER_DIRECTORY` with the published compact pools to replay policies on a CPU. Recreate the frozen question manifest in `JOB`, copy `sources.json`'s `run` object into `JOB/config.json`, and include the two frozen ReASC metadata files. Set `PYTHONPATH` to the general TTC and MMLU full-E2 source directories and use a Python 3.12 environment with SciPy.
