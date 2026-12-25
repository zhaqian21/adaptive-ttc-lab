import json
import sys
from pathlib import Path
from types import SimpleNamespace

root = Path("/root/autodl-tmp/adaptive-ttc-lab")
job = root / "gpqa-truncation-extension-20261129"
sys.path.insert(0, str(job / "code/gpqa-replay"))
from extend_repair import CAP, Task, checkpoint, extension_targets
from score import encode
from transformers import AutoTokenizer

_, targets = extension_targets(job / "baseline-archive", job / "previous-archive")
scorers = {
    "versa": (root / "general-ttc/models/prm_adapter", 23535),
    "dprm": (root / "general-ttc/models-next/dPRM-qwen/adapter", 22701),
}
for name, (folder, marker) in scorers.items():
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    prm = SimpleNamespace(tokenizer=tok, marker=marker, max_context=32768)
    encoded, lengths, errors = 0, [], []
    for group in targets.values():
        for row, prior in group:
            path = checkpoint(job / "checkpoints", row, prior, CAP)
            if not path.is_file():
                continue
            candidate = json.loads(path.read_bytes())
            task = Task(row["task_id"], row["category"], row["question"], tuple(row["options"]))
            steps = list(candidate["steps"])
            if candidate["answer"]:
                answer = candidate["answer"]
                steps.append(f"The answer is ({answer}) {task.options[ord(answer) - ord('A')]}.")
            try:
                ids, _ = encode(prm, name, task.prompt(), steps) if steps else ([], [])
                encoded += 1
                lengths.append(len(ids))
            except ValueError as error:
                errors.append((row["model"], candidate["cot_id"], str(error)))
    print(name, "encoded", encoded, "maximum_input_tokens", max(lengths, default=0), "errors", errors, flush=True)
