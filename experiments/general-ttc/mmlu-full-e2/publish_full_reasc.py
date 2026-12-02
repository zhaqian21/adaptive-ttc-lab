"""Publish the complete ReASC comparison on top of the seven-policy replay PR."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from full_reasc_inputs import N, PAIRS, paths, read


BASE = "codex/mmlu-pro-full-e2-same-pool-ablation"
BRANCH = "codex/mmlu-pro-full-e2-reasc"
BASE_OUTPUT = "experiments/general-ttc/results/mmlu-pro-full-e2-same-pool-ablation"
OUTPUT = "experiments/general-ttc/results/mmlu-pro-full-e2-reasc"
CODE = "experiments/general-ttc/mmlu-full-e2"
TITLE = "Replay ReASC on the complete MMLU-Pro E2 candidate pools"


def publish(base, job):
    parent, ablation, _ = paths(base)
    sys.path.insert(0, str(parent))
    import publish_continuation as github
    api, gh = github.api, github.gh
    os.environ["GODEBUG"] = "http2client=0"
    prior_pr = read(ablation / "published.json")
    revision = prior_pr["headRefOid"]
    if api("GET", f"git/ref/heads/{BASE}")["object"]["sha"] != revision:
        raise ValueError("Prior ablation branch changed")
    checksum = api("GET", f"contents/{BASE_OUTPUT}/SHA256SUMS?ref={revision}")
    manifest = base64.b64decode(checksum["content"])
    if manifest != (ablation / "results/SHA256SUMS").read_bytes():
        raise ValueError("Prior ablation inputs differ from the GitHub PR")

    results = job / "results"
    metadata = read(results / "sources.json")
    if (metadata["ablation"]["commit"] != revision
            or metadata["ablation"]["manifest_sha256"] != sha256(manifest).hexdigest()):
        raise ValueError("ReASC result provenance differs")
    expected = {"README.md", "comparison.csv", "sources.json", *(f"{pair}.jsonl.gz" for pair in PAIRS)}
    check = [line.split() for line in (results / "SHA256SUMS").read_text().splitlines()]
    if len(check) != len(expected) or {name for _, name in check} != expected:
        raise ValueError("Unexpected ReASC output list")
    for digest, name in check:
        if sha256((results / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"ReASC checksum differs: {name}")
    with (results / "comparison.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    reasc = {r["pair"]: r for r in rows if r["method"] == "reasc"}
    if (len(rows) != 32 or set(reasc) != set(PAIRS)
            or any(int(r["questions"]) != N or int(r["prm_calls"]) != 0 for r in reasc.values())):
        raise ValueError("Incomplete ReASC comparison")
    files = {f"{OUTPUT}/{name}": results / name for name in expected | {"SHA256SUMS"}}
    files.update({f"{CODE}/{name}": job / name for name in (
        "full_reasc_inputs.py", "full_reasc_run.py", "bench_full_reasc.py", "publish_full_reasc.py", "wait_full_reasc.sh")})
    with ThreadPoolExecutor(max_workers=4) as workers:
        blobs = list(workers.map(github.upload, sorted(files.items())))
    base_tree = api("GET", f"git/commits/{revision}")["tree"]["sha"]
    tree = api("POST", "git/trees", {"base_tree": base_tree, "tree": blobs})["sha"]
    try:
        commit = api("GET", f"git/ref/heads/{BRANCH}")["object"]["sha"]
    except RuntimeError as error:
        if "HTTP 404" not in str(error):
            raise
        commit = api("POST", "git/commits", {"message": TITLE, "tree": tree, "parents": [revision]})["sha"]
        try:
            api("POST", "git/refs", {"ref": f"refs/heads/{BRANCH}", "sha": commit})
        except RuntimeError:
            if api("GET", f"git/ref/heads/{BRANCH}")["object"]["sha"] != commit:
                raise
    head = api("GET", f"git/commits/{commit}")
    if head["tree"]["sha"] != tree or [p["sha"] for p in head["parents"]] != [revision]:
        raise ValueError("ReASC branch differs from the validated publication")
    url = gh("pr", "list", "--repo", github.REPO, "--head", BRANCH, "--base", BASE,
             "--state", "open", "--json", "url", "--jq", ".[0].url // empty")
    if not url:
        url = gh("pr", "create", "--repo", github.REPO, "--head", BRANCH, "--base", BASE,
                 "--title", TITLE, "--body-file", str(results / "README.md"))
    pr = json.loads(gh("pr", "view", url, "--json", "number,url,state,headRefOid"))
    if pr["headRefOid"] != commit or pr["state"] != "OPEN":
        raise ValueError("ReASC PR is not pointing to the verified commit")
    remote = {entry["filename"]: entry["sha"] for entry in api("GET", f"pulls/{pr['number']}/files?per_page=100")}
    if remote != {entry["path"]: entry["sha"] for entry in blobs}:
        raise ValueError("GitHub PR contains a different set of files or blobs")
    data = api("GET", f"contents/{OUTPUT}/SHA256SUMS?ref={commit}")
    if base64.b64decode(data["content"]) != (results / "SHA256SUMS").read_bytes():
        raise ValueError("ReASC manifest differs on GitHub")
    print(json.dumps(pr), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    publish(args.base.resolve(), args.job.resolve())
