"""Add audited AGIEval outputs to the existing implementation PR."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess


RESULTS = "experiments/general-ttc/results/agieval-reasc-transfer"


def command(args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def run(job, *, result_path=RESULTS, target_branch="codex/agieval-reasc-transfer",
        commit_message="Add audited AGIEval paired results and replay pools"):
    publication = json.loads((job / "publication.json").read_bytes())
    repo, branch, pr, code = (publication[k] for k in ("repo", "branch", "pr", "code_commit"))
    if repo != "zhaqian21/adaptive-ttc-lab" or branch != target_branch:
        raise ValueError("Unexpected destination repository or branch")
    source = job / "results"
    remote = json.loads(command(["gh", "pr", "view", str(pr), "--repo", repo,
                                 "--json", "state,headRefOid,headRefName,url"]))
    if remote["state"] != "OPEN" or remote["headRefName"] != branch:
        raise ValueError("Benchmark publication PR is unavailable")
    listed = {}
    for line in (source / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        path = source / name
        if path.stat().st_size >= 95 * 1024 ** 2:
            raise ValueError(f"Oversize compact result shard: {name}")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Result file checksum differs: {name}")
        listed[name] = digest
    expected = {"comparison.csv", "README.md", "dataset.json", "sources.json", "raw-archive.sha256",
                *(f"{model}-replay-pool.jsonl.gz" for model in ("qwen", "llama")),
                *(f"{model}-{prm}-predictions.jsonl.gz" for model in ("qwen", "llama") for prm in ("dprm", "versa"))}
    if set(listed) != expected:
        raise ValueError("Unexpected result archive file list")
    worktree = job / "publication-worktree"
    git = ["git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
           "-c", "http.version=HTTP/1.1"]
    if not worktree.exists():
        command([*git, "clone", "--depth=1", "--filter=blob:none", "--sparse", "--no-tags", "--single-branch",
                 "--branch", branch, f"https://github.com/{repo}.git", str(worktree)])
    head = command([*git, "rev-parse", "HEAD"], worktree)
    if remote["headRefOid"] not in (code, head):
        raise ValueError("PR was updated outside the benchmark publication job")
    destination = worktree / result_path
    destination.mkdir(parents=True, exist_ok=True)
    for name in sorted(expected | {"SHA256SUMS"}):
        shutil.copyfile(source / name, destination / name)
    command([*git, "add", "--sparse", "--", result_path], worktree)
    changed = command([*git, "diff", "--cached", "--name-only"], worktree).splitlines()
    if changed:
        if head != code or set(changed) != {f"{result_path}/{name}" for name in expected | {"SHA256SUMS"}}:
            raise ValueError("Unexpected publication working tree changes")
        command([*git, "-c", "user.name=Codex", "-c", "user.email=codex@openai.com",
                 "commit", "-m", commit_message], worktree)
        head = command([*git, "rev-parse", "HEAD"], worktree)
    if remote["headRefOid"] != head:
        command([*git, "push", "origin", f"HEAD:refs/heads/{branch}"], worktree)
    remote = json.loads(command(["gh", "pr", "view", str(pr), "--repo", repo, "--json", "headRefOid,url"]))
    if remote["headRefOid"] != head:
        raise ValueError("GitHub PR head differs after publication")
    remote_manifest = subprocess.check_output(["gh", "api", "-H", "Accept: application/vnd.github.raw+json",
                                               f"repos/{repo}/contents/{result_path}/SHA256SUMS?ref={head}"])
    if remote_manifest != (source / "SHA256SUMS").read_bytes():
        raise ValueError("GitHub artifact manifest differs")
    files = json.loads(command(["gh", "api", f"repos/{repo}/pulls/{pr}/files?per_page=100"]))
    published = {row["filename"]: row["sha"] for row in files if row["filename"].startswith(result_path + "/")}
    if published != {f"{result_path}/{name}": command([*git, "rev-parse", f"HEAD:{result_path}/{name}"], worktree)
                     for name in expected | {"SHA256SUMS"}}:
        raise ValueError("GitHub result objects differ")
    output = job / "published.json"
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(remote, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, output)
    print(remote["url"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    run(parser.parse_args().job)
