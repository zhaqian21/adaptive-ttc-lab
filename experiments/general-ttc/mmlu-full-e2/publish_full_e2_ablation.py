"""Open and verify the full E2 ablation PR after the continuation PR exists."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


BASE_BRANCH = "codex/mmlu-pro-full-e2-no-stop"
BRANCH = "codex/mmlu-pro-full-e2-same-pool-ablation"
CODE = "experiments/general-ttc/mmlu-full-e2"
OUTPUT = "experiments/general-ttc/results/mmlu-pro-full-e2-same-pool-ablation"
TITLE = "Replay seven E2 ablations on the complete MMLU-Pro pools"


def publish(job, continuation):
    sys.path.insert(0, str(continuation))
    import publish_continuation as github
    api, gh = github.api, github.gh

    os.environ["GODEBUG"] = "http2client=0"
    parent_pr = json.loads((continuation / "published.json").read_bytes())
    parent = parent_pr["headRefOid"]
    if api("GET", f"git/ref/heads/{BASE_BRANCH}")["object"]["sha"] != parent:
        raise ValueError("Continuation branch changed")
    published = api("GET", f"pulls/{parent_pr['number']}")
    if published["head"]["sha"] != parent:
        raise ValueError("Continuation PR head differs from the recorded commit")
    data = api("GET", f"contents/{github.OUTPUT}/SHA256SUMS?ref={parent}")
    manifest = base64.b64decode(data["content"])
    if manifest != (continuation / "results/SHA256SUMS").read_bytes():
        raise ValueError("Remote continuation manifest differs from the replay input")

    results = job / "results"
    metadata = json.loads((results / "sources.json").read_bytes())
    if (metadata["continuation_commit"] != parent
            or metadata["continuation_manifest_sha256"] != sha256(manifest).hexdigest()):
        raise ValueError("Replay provenance differs")
    expected = {"README.md", "comparison.csv", "sources.json",
                "qwen-dprm.jsonl.gz", "llama-dprm.jsonl.gz", "qwen-versa.jsonl.gz", "llama-versa.jsonl.gz"}
    items = [line.split() for line in (results / "SHA256SUMS").read_text().splitlines()]
    if {name for _, name in items} != expected or len(items) != len(expected):
        raise ValueError("Unexpected result file list")
    for digest, name in items:
        if sha256((results / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Replay checksum differs for {name}")
    files = {f"{OUTPUT}/{name}": results / name for name in expected | {"SHA256SUMS"}}
    files.update({f"{CODE}/{name}": job / name for name in (
        "replay_full_e2_ablation.py", "publish_full_e2_ablation.py", "wait_full_e2_ablation.sh")})
    with ThreadPoolExecutor(max_workers=4) as pool:
        blobs = list(pool.map(github.upload, sorted(files.items())))
    base_tree = api("GET", f"git/commits/{parent}")["tree"]["sha"]
    tree = api("POST", "git/trees", {"base_tree": base_tree, "tree": blobs})["sha"]
    try:
        commit = api("GET", f"git/ref/heads/{BRANCH}")["object"]["sha"]
    except RuntimeError as error:
        if "HTTP 404" not in str(error):
            raise
        commit = api("POST", "git/commits", {"message": TITLE, "tree": tree, "parents": [parent]})["sha"]
        try:
            api("POST", "git/refs", {"ref": f"refs/heads/{BRANCH}", "sha": commit})
        except RuntimeError:
            if api("GET", f"git/ref/heads/{BRANCH}")["object"]["sha"] != commit:
                raise
    head = api("GET", f"git/commits/{commit}")
    if head["tree"]["sha"] != tree or [p["sha"] for p in head["parents"]] != [parent]:
        raise ValueError("Existing replay branch differs")
    url = gh("pr", "list", "--repo", github.REPO, "--head", BRANCH, "--base", BASE_BRANCH,
             "--state", "open", "--json", "url", "--jq", ".[0].url // empty")
    if not url:
        url = gh("pr", "create", "--repo", github.REPO, "--head", BRANCH, "--base", BASE_BRANCH,
                 "--title", TITLE, "--body-file", str(results / "README.md"))
    pr = json.loads(gh("pr", "view", url, "--json", "number,url,state,headRefOid"))
    if pr["headRefOid"] != commit or pr["state"] != "OPEN":
        raise ValueError("Published PR head differs")
    remote_files = {f["filename"]: f["sha"] for f in api("GET", f"pulls/{pr['number']}/files?per_page=100")}
    if remote_files != {f["path"]: f["sha"] for f in blobs}:
        raise ValueError("Published PR file IDs differ")
    remote = api("GET", f"contents/{OUTPUT}/SHA256SUMS?ref={commit}")
    if base64.b64decode(remote["content"]) != (results / "SHA256SUMS").read_bytes():
        raise ValueError("Published PR artifact manifest differs")
    print(json.dumps(pr), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("continuation", type=Path)
    args = parser.parse_args()
    publish(args.job.resolve(), args.continuation.resolve())
