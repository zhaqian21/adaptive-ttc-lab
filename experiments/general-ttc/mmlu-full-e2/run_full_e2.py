"""Queue four MMLU-Pro E2 extensions after the full E1 generation."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


PAIRS = (("qwen-dprm", "qwen", "dprm"), ("llama-dprm", "llama", "dprm"),
         ("qwen-versa", "qwen", "versa"), ("llama-versa", "llama", "versa"))
FRAMEWORK_COMMIT = "275f76459db89fab7ceca84b46d8f0373d224513"
FRAMEWORK_FILES = {
    "run.py": "8b47e9bff65b225193f05c39fefc903b7a37c5ed12b3c54d8ce848348f795768",
    "inference.py": "fb1e3c5b486c35f51ae78cd4051a2c8967fd629f599253cc51b6e8e06eb4b564",
    "serve_prm.py": "a25f19408665116609e9fa879e339c43848bcd6eb4036da7b3bc062432ea4beb",
    "serve_dprm.py": "04a9840aaae3f7969696e3e5dfe0452093cde4c2e5cd6302ef317f0acfaf376a",
}
HISTORICAL_SHA = "9246bdbb6f285f89babb74cbefa6cd3f8e443f79bf798130c867ab2d4b509dd0"
BUDGET = {"method": "E2", "outer_k": 10, "seed": 0, "max_tokens": 1024,
          "search_steps": 2, "workers": 96, "prm_aggregation": "min", "agreement_stop": 5}


def read(path):
    return json.loads(path.read_bytes())


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prior_run(framework, transfer, pair):
    if pair == "qwen-dprm":
        return framework / "results/mmlu-pro-e2-online/runs/stop5-min"
    return transfer / "results/mmlu-pro-e2-transfer/runs" / pair / "stop5-min"


def plan(project, e1):
    framework = project / "e2-online-publication/experiments/general-ttc"
    transfer = project / "e2-transfer-publication/experiments/general-ttc"
    for name, expected in FRAMEWORK_FILES.items():
        if digest(framework / name) != expected:
            raise ValueError(f"PR #46 framework file changed: {name}")
    if digest(project / "mmlu-pro-1400.json") != HISTORICAL_SHA:
        raise ValueError("Historical warmup manifest differs")
    manifest = e1 / "inputs/mmlu-pro-new.json"
    fresh = read(manifest)["questions"]
    ids = [r["id"] for r in fresh]
    if len(ids) != len(set(ids)) or len(ids) != 10632:
        raise ValueError("Use the exact E1 complement")
    frozen_ids = {r["id"] for r in read(project / "mmlu-pro-1400.json")["questions"]}
    if frozen_ids.intersection(ids):
        raise ValueError("Complement overlaps the frozen run")
    historical = {}
    for pair, _, _ in PAIRS:
        config = read(prior_run(framework, transfer, pair) / "config.json")
        if (any(config.get(key) != v for key, v in BUDGET.items())
                or config["manifest_sha256"] != HISTORICAL_SHA
                or config["questions"] != [r["id"] for r in read(project / "mmlu-pro-1400.json")["questions"]]):
            raise ValueError(f"Historical online configuration differs: {pair}")
        historical[pair] = config
    return framework, transfer, manifest, historical


def run(args):
    import fcntl

    project, e1, runtime = (p.resolve() for p in (args.project, args.e1, args.runtime))
    framework, transfer, manifest, historical = plan(project, e1)
    manifest_sha = digest(manifest)
    if args.check:
        print("Validated 10,632-question complement and original online configuration for all four pairs.")
        return
    for model in ("qwen", "llama"):
        summary = read(e1 / "runs" / model / "summary.json")
        if summary["questions"] != 10632 or summary["manifest_sha256"] != manifest_sha:
            raise ValueError(f"E1 is not complete on the same complement: {model}")

    sys.path.insert(0, str(transfer / "e2-transfer"))
    protocol = module(transfer / "e2-transfer/run_transfer.py", "prior_e2_protocol")
    services = module(project / "extension-mmlu-pro/run_matrix.py", "same_model_services")
    services.queue = runtime
    services.source = framework
    code = runtime / "serve_dprm.py"
    deps = runtime / "dprm-deps"
    for link, target in ((code, framework / "serve_dprm.py"), (deps, project / "e2-transfer/dprm-deps")):
        if not link.exists():
            link.symlink_to(target)
        if link.resolve() != target.resolve():
            raise ValueError(f"Unexpected service dependency: {link}")
    shutil.copyfile(project / "e2-transfer/dprm-deps.exit", runtime / "dprm-deps.exit")
    generator_pid = runtime / "generator.pid"
    scorer_pid = runtime / "scorer.pid"
    if not scorer_pid.exists():
        services.write(scorer_pid, "0\n")

    def stop_generator():
        services.stop(generator_pid, 18420, lambda command: "serve" in command and "18420" in command
                      and any(str(p) in command for _, p in services.models.values()), group=True)

    def stop_scorer():
        allowed = {str(code), str(framework / "serve_prm.py")}
        services.stop(scorer_pid, 18423, lambda command: bool(allowed.intersection(command)))

    with (runtime / "queue.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(["nvidia-smi", "-L"], check=True)
        try:
            stop_generator()
            stop_scorer()
            for pair, gen, prm in PAIRS:
                out = runtime / "runs" / pair
                if (out / "summary.json").is_file():
                    summary = read(out / "summary.json")
                    if summary["questions"] != 10632 or summary["manifest_sha256"] != manifest_sha:
                        raise ValueError(f"Unexpected completed configuration for {pair}")
                    services.log(f"{pair} already complete")
                    continue
                alias = historical[pair]["generator"]
                records = runtime / "records" / pair
                records.mkdir(parents=True, exist_ok=True)
                for attempt in range(1, 4):
                    services.stage(f"Loading {pair}, attempt {attempt}")
                    services.scorer(prm)
                    if services.generator(gen) != alias or services.ready_scorer(prm) != historical[pair]["scorer"]:
                        raise ValueError(f"Scorer or generator differs from the pinned online run: {pair}")
                    environment = {
                        "pair": pair, "historical_framework_commit": FRAMEWORK_COMMIT,
                        "manifest_sha256": manifest_sha, "historical_settings": BUDGET,
                        "generator": alias, "scorer": services.ready_scorer(prm),
                        "generator_flags": services.cmdline(services.pid_of(generator_pid))[2:],
                        "version": services.get(services.generator_url.rsplit("/v1", 1)[0] + "/version"),
                        "warmup_questions": 8, "warmup_workers": 8, "warmup_policy": "k10-mean",
                    }
                    services.write(records / "environment.json", json.dumps(environment, indent=2) + "\n")
                    warmup = runtime / "warmup" / pair / f"{time.time_ns()}"
                    rc = protocol.execute(warmup, records / "warmup.log", FRAMEWORK_COMMIT, "mean", None,
                                          8, 8, generator_model=alias, framework=framework,
                                          manifest=project / "mmlu-pro-1400.json", services=services)
                    if not rc:
                        services.stage(f"Running {pair} c96")
                        rc = protocol.execute(out, records / "stop5-min.log", FRAMEWORK_COMMIT, "min", 5, 96,
                                              generator_model=alias, framework=framework, manifest=manifest,
                                              services=services)
                    stop_generator()
                    if not rc:
                        result = read(out / "summary.json")
                        config = read(out / "config.json")
                        if result["questions"] != 10632 or config["manifest_sha256"] != manifest_sha:
                            raise ValueError(f"Wrong formal coverage for {pair}")
                        services.log(f"{pair} completed {result['correct']}/10632")
                        break
                    services.log(f"Restarting unfinished work for {pair}")
                    stop_scorer()
                    time.sleep(5)
                else:
                    raise RuntimeError(f"Unfinished questions after 3 attempts: {pair}")
            services.stage("Four E2 model pairs completed")
        finally:
            stop_generator()
            stop_scorer()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "e1", "runtime"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args())
