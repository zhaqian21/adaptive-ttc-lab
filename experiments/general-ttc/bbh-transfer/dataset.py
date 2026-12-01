"""Prepare the pinned BIG-Bench Hard release and its answer rules."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from unicodedata import normalize
from zipfile import ZipFile


REVISION = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
ARCHIVE_SHA256 = "f5c7b0b58c65b9a28fa04b36c301e2db0c6997d7ba90cb89f4569680cd0fe530"
OPTIONS = re.compile(r"^\(([A-Z])\)[ \t]+(.+)$", re.MULTILINE)
OPTION_LABEL = re.compile(r"\(([A-Z])\)|([A-Z])[.)]?", re.IGNORECASE)
ENUMS = {
    "boolean_expressions": ("true", "false"),
    "formal_fallacies": ("valid", "invalid"),
    **{task: ("yes", "no") for task in ("causal_judgement", "navigate", "sports_understanding", "web_of_lies")},
}
SHORT_ANSWERS = {
    "dyck_languages": "brackets", "word_sorting": "words",
    "multistep_arithmetic_two": "integer", "object_counting": "integer",
}
SIZE_EXCEPTIONS = {"causal_judgement": 187, "penguins_in_a_table": 146, "snarks": 178}
UNMAPPED_GOLD = {"bbh-movie_recommendation-0163", "bbh-ruin_names-0099", "bbh-ruin_names-0144"}
SINGLE_OPTION = "bbh-snarks-0088"


def canonical_answer(value, row):
    value = normalize("NFKC", value).strip().strip("`").strip()
    kind = row["answer_kind"]
    if kind == "option-letter":
        match = OPTION_LABEL.fullmatch(value)
        if match:
            label = (match[1] or match[2]).upper()
            if label in row["choices"]:
                return label
        text = " ".join(value.split()).casefold()
        labels = [label for label, choice in row["choices"].items() if " ".join(choice.split()).casefold() == text]
        return labels[0] if len(labels) == 1 else None
    if kind == "brackets":
        value = "".join(value.split())
        return value if re.fullmatch(r"[\])}>]+", value) else None
    if kind == "words":
        value = " ".join(value.rstrip(".").lower().split())
        source = row["question"].rsplit("List:", 1)[-1].lower().split()
        return value if value and Counter(value.split()) == Counter(source) else None
    value = value.rstrip(".").casefold()
    if kind == "integer":
        return str(int(value)) if re.fullmatch(r"[+-]?[0-9]{1,64}", value) else None
    if row["category"] == "sports_understanding":
        value = {"plausible": "yes", "implausible": "no", "unplausible": "no"}.get(value, value)
    if row["category"] == "web_of_lies":
        person = re.search(r"\bdoes ([\w-]+) tell the truth\?\s*$", row["question"], re.IGNORECASE)
        statement = re.fullmatch(r"([\w-]+) (tells the truth|lies|tells a lie|does not tell the truth)", value)
        if person and statement and person[1].casefold() == statement[1]:
            value = "yes" if statement[2] == "tells the truth" else "no"
    return value if value in ENUMS[row["category"]] else None


def encode(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def load_release(archive):
    digest = sha256(archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("BBH source archive checksum differs")
    questions, source, anomalous = [], {}, set()
    with ZipFile(archive) as package:
        data_prefix = f"BIG-Bench-Hard-{REVISION}/bbh/"
        names = sorted(name for name in package.namelist()
                       if name.startswith(data_prefix) and name.endswith(".json") and "/" not in name[len(data_prefix):])
        for name in names:
            task = Path(name).stem
            raw = package.read(name)
            examples = json.loads(raw)["examples"]
            if len(examples) != SIZE_EXCEPTIONS.get(task, 250):
                raise ValueError(f"Unexpected BBH count: {task}")
            source[task] = {"count": len(examples), "sha256": sha256(raw).hexdigest()}
            for index, example in enumerate(examples):
                qid = f"bbh-{task}-{index:04d}"
                question, target = (example[key] for key in ("input", "target"))
                kind = SHORT_ANSWERS.get(task, "enumerated" if task in ENUMS else "option-letter")
                section = question.rsplit("\nOptions:", 1)
                options = dict(OPTIONS.findall(section[-1])) if kind == "option-letter" and len(section) == 2 else {}
                if kind == "option-letter" and len(options) < (1 if qid == SINGLE_OPTION else 2):
                    raise ValueError(f"Could not read BBH option labels for {qid}")
                row = {
                    "id": qid, "category": task, "question": question, "choices": options,
                    "answer_kind": kind, "target_raw": target,
                    "format_group": "option-letter" if options else "short-answer",
                }
                answer = canonical_answer(target, row)
                if answer is None:
                    anomalous.add(qid)
                    # Preserve the source target and its place in the full denominator.
                    answer = "source-unmapped:" + target
                questions.append({**row, "answer": answer})
    if len(source) != 27 or len(questions) != 6511 or anomalous != UNMAPPED_GOLD:
        raise ValueError(f"Pinned BBH coverage or unmapped gold labels differ: {sorted(anomalous)}")
    return questions, {
        "dataset": "BIG-Bench Hard", "dataset_revision": REVISION, "source_archive_sha256": digest,
        "source_tasks": source, "original_count": len(questions), "conceptual_tasks": 23,
        "unmapped_gold_ids": sorted(anomalous), "single_option_ids": [SINGLE_OPTION],
    }


def freeze(archive, output):
    questions, provenance = load_release(archive)
    smoke = [row for row in questions if int(row["id"].rsplit("-", 1)[-1]) in (0, 1)]
    for directory, selected in ((output, questions), (output / "smoke", smoke)):
        directory.mkdir(parents=True, exist_ok=True)
        info = {**provenance, "questions": len(selected),
                "task_counts": dict(Counter(row["category"] for row in selected)),
                "format_counts": dict(Counter(row["format_group"] for row in selected))}
        data = encode({"metadata": info, "questions": selected})
        info["manifest_sha256"] = sha256(data).hexdigest()
        (directory / "questions.json.gz").write_bytes(gzip.compress(data, mtime=0))
        (directory / "manifest.json").write_bytes((json.dumps(info, indent=2) + "\n").encode())
        print(directory.name, len(selected), info["manifest_sha256"], info["format_counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    freeze(options.archive, options.output)
