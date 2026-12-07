# Qwen2.5-14B-Instruct Scaling Evaluation on MMLU-Pro 1,400

Runs frozen 1,400-question MMLU-Pro (14 categories x 100) with `Qwen/Qwen2.5-14B-Instruct` (BF16, `max_model_len=4096`, `max_tokens=1024`, `K=10`, raw top-20 logprobs) followed by frozen `dPRM` and `VersaPRM` process scoring and full policy replay.
