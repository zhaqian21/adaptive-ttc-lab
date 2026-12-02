"""Publish the audited full MMLU-Pro early-stopping ablation."""

import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep


REPO = "zhaqian21/adaptive-ttc-lab"
BASE_BRANCH = "codex/mmlu-pro-full-e2-stop5-min"
BRANCH = "codex/mmlu-pro-full-e2-no-stop"
PARENT = "573e3dfe0687162fb190138f9134eecb00a48494"
CODE = "experiments/general-ttc/mmlu-full-e2"
OUTPUT = "experiments/general-ttc/results/mmlu-pro-full-e2-no-stop"
TITLE = "Ablate five-answer early stopping on the full MMLU-Pro E2 test split"


def gh(*args, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    for attempt in range(4):
        try:
            proc = subprocess.run(["gh", *args], input=data, capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            error = "GitHub request timed out"
        else:
            if proc.returncode == 0:
                return proc.stdout.decode().strip()
            error = proc.stderr.decode(errors="replace").strip()
            if any(status in error for status in ("HTTP 401", "HTTP 403", "HTTP 404", "HTTP 422")):
                break
        sleep(attempt + 1)
    raise RuntimeError(error)


def api(method, endpoint, payload=None):
    options = ("--input", "-") if payload is not None else ()
    return json.loads(gh("api", "--method", method, f"repos/{REPO}/{endpoint}", *options, payload=payload))


def upload(item):
    destination, path = item
    data = path.read_bytes()
    oid = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    response = api("POST", "git/blobs", {"encoding": "base64", "content": base64.b64encode(data).decode()})
    if response["sha"] != oid:
        raise ValueError(f"GitHub blob differs for {destination}")
    return {"path": destination, "mode": "100644", "type": "blob", "sha": oid}


def publish(job):
    os.environ["GODEBUG"] = "http2client=0"
    if api("GET", f"git/ref/heads/{BASE_BRANCH}")["object"]["sha"] != PARENT:
        raise ValueError("PR #59 head changed")
    results = job / "results"
    entries = [line.split() for line in (results / "SHA256SUMS").read_text().splitlines()]
    pairs = ("qwen-dprm", "llama-dprm", "qwen-versa", "llama-versa")
    expected = {"README.md", "comparison.csv"}
    for pair in pairs:
        expected.update({f"{pair}.jsonl.gz", f"{pair}-summary.json", f"{pair}-environment.json"})
        summary = json.loads((results / f"{pair}-summary.json").read_bytes())
        if summary["pair"] != pair or summary["questions"] != 12032:
            raise ValueError(f"Missing full-scale results for {pair}")
    if {name for _, name in entries} != expected or len(entries) != len(expected):
        raise ValueError("Result artifact list differs")
    for digest, name in entries:
        if sha256((results / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Result checksum differs for {name}")
    files = {f"{OUTPUT}/{name}": results / name for name in expected | {"SHA256SUMS"}}
    files.update({f"{CODE}/{name}": job / name for name in (
        "continue_full_e2.py", "publish_continuation.py", "run_continuation.sh")})

    with ThreadPoolExecutor(max_workers=4) as pool:
        tree_entries = list(pool.map(upload, sorted(files.items())))
    base_tree = api("GET", f"git/commits/{PARENT}")["tree"]["sha"]
    tree = api("POST", "git/trees", {"base_tree": base_tree, "tree": tree_entries})["sha"]
    try:
        commit = api("GET", f"git/ref/heads/{BRANCH}")["object"]["sha"]
    except RuntimeError as error:
        if "HTTP 404" not in str(error):
            raise
        commit = api("POST", "git/commits", {
            "message": TITLE, "tree": tree, "parents": [PARENT],
        })["sha"]
        try:
            api("POST", "git/refs", {"ref": f"refs/heads/{BRANCH}", "sha": commit})
        except RuntimeError:
            if api("GET", f"git/ref/heads/{BRANCH}")["object"]["sha"] != commit:
                raise
    head = api("GET", f"git/commits/{commit}")
    if head["tree"]["sha"] != tree or [p["sha"] for p in head["parents"]] != [PARENT]:
        raise ValueError("Existing branch has different contents")
    current = gh("pr", "list", "--repo", REPO, "--head", BRANCH, "--base", BASE_BRANCH,
                 "--state", "open", "--json", "url", "--jq", ".[0].url // empty")
    url = current or gh("pr", "create", "--repo", REPO, "--head", BRANCH, "--base", BASE_BRANCH,
                        "--title", TITLE, "--body-file", str(results / "README.md"))
    pr = json.loads(gh("pr", "view", url, "--json", "number,url,state,headRefOid"))
    if pr["headRefOid"] != commit or pr["state"] != "OPEN":
        raise ValueError("PR does not point to the validated commit")
    remote_files = {r["filename"]: r["sha"] for r in api("GET", f"pulls/{pr['number']}/files?per_page=100")}
    if remote_files != {r["path"]: r["sha"] for r in tree_entries}:
        raise ValueError("Published PR differs from the local archive")
    checksum = api("GET", f"contents/{OUTPUT}/SHA256SUMS?ref={commit}")
    if base64.b64decode(checksum["content"]) != (results / "SHA256SUMS").read_bytes():
        raise ValueError("GitHub result manifest differs")
    print(json.dumps(pr), flush=True)


if __name__ == "__main__":
    publish(Path(sys.argv[1]).resolve())
