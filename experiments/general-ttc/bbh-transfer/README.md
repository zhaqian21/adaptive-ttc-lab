# BIG-Bench Hard full transfer

Evaluate five-answer agreement stopping with minimum-step PRM selection on all 6,511 examples in the pinned BBH release. Use the same Qwen and Llama revisions, dPRM and VersaPRM assets, and generation settings as the AGIEval run. Use a BBH-specific zero-shot prompt with one reasoning step per line and a separate final answer.

- The 27 published JSON files represent 23 task families. The report includes both question-weighted accuracy and the macro-average that first groups Logical Deduction and Tracking Shuffled Objects by task family.
- Use the task-defined answer formats for option letters, enumerated answers, integers, closing brackets, and word sorting. One malformed source item provides a single option. Three other reference answers cannot be mapped to their displayed options. Keep all four items in the full result, with the original labels and a source audit flag.
- Each generator produces ten ordered candidates per question. Store raw output, seed, input and output token counts, finish reason, and raw sampled plus top-20 log probabilities. Both scorers grade the exact same two candidate pools.
- The primary replay uses unanimity at five and otherwise ranks ten candidates by minimum step score. The ablations use fixed ten, mean step score, and majority vote without PRM. Also report single sampled candidate, fixed K sweeps, token-matched K mixtures, the frozen ReASC variants, 3→5→10 PRM-gap sampling, lowest-two means, and answer-level score aggregation.

## Reproduce

1. Fetch the original repository archive at the commit specified in `dataset.py` and run `dataset.py --archive RELEASE.zip --output JOB`. The script verifies the release digest and writes the full manifest and a smoke subset with two source items per task file.
2. Put the runtime configuration in `JOB/config.json` and `JOB/smoke/config.json` with their corresponding question hashes. Keep model versions and generation settings fixed. Put the frozen ReASC metadata from PR #68 and PR #64 in `JOB/reasc-frozen.json` and `JOB/reasc-frozen-64.json`. The replay verifies their digests.
3. Install the historical framework modules and assets manifest in `JOB/framework`, the shared AGIEval collect, replay, publication, and PRM batch modules in `JOB/shared`, and these BBH scripts in `JOB/code`. Run `host.sh JOB` on the AutoDL instance. This validates all 27 task files on both generators and PRMs before running the full pool. Completed shards are checkpointed and reused on retry.
4. Set `JOB/publication.json` to the destination implementation PR and its code commit. The host verifies the result manifest and GitHub objects after publication. The PR carries compact pools and per-question results. The large raw generation and step-score archive stays on AutoDL with file checksums published in the PR.

To replay from the published compact pools on a CPU, regenerate the frozen question manifest in `JOB`. Copy the `run` object in the results' `sources.json` to `JOB/config.json` and include the two frozen ReASC metadata files. Set `PYTHONPATH` as above and use Python with SciPy.

```sh
python -B JOB/code/run.py replay --job JOB --compact RESULTS --output REPLAY_OUTPUT
```
