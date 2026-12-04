"""Runs the whole routing study, step by step. Every step is one of the scripts in scripts/.

    python run_all.py --check           10-minute GPU check on 8 questions (nothing is kept)
    python run_all.py                   all answers, signals and samples (GPU), then validation
    python run_all.py --no-gpu          validation again from the saved answers
    python run_all.py --stage test --no-gpu    the final test run; it runs only once

Anything already saved in data/ is skipped, so a stopped run can be started again.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = ["val", "train", "test"]
SIGNAL_SETS = ["proposal_v1", "combo_free", "proposal_plus_consistency"]
# Used when the temperature signal has been computed for every split the run reads.
TEMPERATURE_SETS = ["proposal_plus_temperature", "proposal_plus_temperature_consistency"]
LOG = None


def say(text):
    print(text, flush=True)
    if LOG:
        LOG.write(text + "\n")
        LOG.flush()


def run(script, *args, data_dir=None):
    """Run one script with this Python, copy its output to the log, and stop if it fails."""
    say(f"$ python {script} {' '.join(args)}")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if data_dir:
        env["ROUTER_DATA_DIR"] = data_dir
    proc = subprocess.Popen([sys.executable, script, *args], cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        print(line, end="", flush=True)
        if LOG:
            LOG.write(line)
    if proc.wait() != 0:
        say(f"STOP: {script} failed. Fix the error above and run the same command again.")
        sys.exit(1)


def large_model_flags():
    """The 8B model in 4-bit only on a GPU under 20 GB. Asked in a short separate Python,
    so this process never holds GPU memory while the models run."""
    ask = "import torch; p = torch.cuda.get_device_properties(0); print(p.total_memory / 2**30, p.name)"
    out = subprocess.run([sys.executable, "-c", ask], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("STOP: no GPU found. Use --no-gpu to run only the analysis.")
    gb, name = out.stdout.split(maxsplit=1)
    say(f"GPU: {name.strip()}, {float(gb):.0f} GB")
    return ["--load-4bit"] if float(gb) < 20 else []


def make_answers(splits, batch, samples, limit=None, data_dir=None):
    """Both models answer each split; the small model adds P(True), embeddings, samples and
    the temperature signal."""
    big = large_model_flags()
    cap = ["--limit", str(limit)] if limit else []
    for split in splits:
        run("scripts/generate.py", "--role", "small", "--split", split, "--batch-size", batch, *cap, data_dir=data_dir)
        run("scripts/generate.py", "--role", "large", "--split", split, "--batch-size", batch, *big, *cap, data_dir=data_dir)
        run("scripts/extra_signals.py", "--split", split, *cap, data_dir=data_dir)
        run("scripts/consistency.py", "--split", split, "--samples", samples, "--batch-size", batch, *cap, data_dir=data_dir)
        run("scripts/temperature_signals.py", "--split", split, "--batch-size", batch, *cap, data_dir=data_dir)


def gpu_check(batch, samples):
    """Every GPU step on the first 8 validation questions, in a folder that is deleted after."""
    check = ROOT / "data_check"
    shutil.rmtree(check, ignore_errors=True)
    (check / "splits").mkdir(parents=True)
    shutil.copy(ROOT / "data/splits/val.jsonl", check / "splits")
    make_answers(["val"], batch, samples, limit=8, data_dir="data_check")
    for name in ["small_val", "large_val", "small_val_signals", "small_val_consistency", "small_val_temperature"]:
        rows = (check / "cache" / f"{name}.jsonl").read_text().splitlines()
        if len(rows) != 8:
            sys.exit(f"STOP: {name} has {len(rows)} rows, expected 8")
    right = sum(json.loads(r)["correct"] for r in (check / "cache/small_val.jsonl").read_text().splitlines())
    shutil.rmtree(check)
    say(f"GPU check passed: the small model got {right} of 8 right, every file has 8 rows.")


def measure_latency():
    """Both models answer 200 test questions one at a time, only to time them."""
    splits = ROOT / "data_latency/splits"
    splits.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "data/splits/test.jsonl", splits)
    big = large_model_flags()
    run("scripts/generate.py", "--role", "small", "--split", "test", "--limit", "200", data_dir="data_latency")
    run("scripts/generate.py", "--role", "large", "--split", "test", "--limit", "200", *big, data_dir="data_latency")


def check_models():
    """Every split must come from the same two models."""
    models = (f"small={os.environ.get('ROUTER_SMALL_MODEL', 'Qwen/Qwen3-1.7B')} "
              f"large={os.environ.get('ROUTER_LARGE_MODEL', 'Qwen/Qwen3-8B')}")
    saved = ROOT / "data/run_models.txt"
    if saved.exists() and saved.read_text().strip() != models:
        sys.exit(f"STOP: data/ holds answers from '{saved.read_text().strip()}', now '{models}'. Use a fresh folder.")
    saved.write_text(models + "\n")


def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["val", "test"], default="val")
    ap.add_argument("--no-gpu", action="store_true", help="skip the model steps, use the saved answers")
    ap.add_argument("--check", action="store_true", help="only the 8-question GPU check")
    ap.add_argument("--batch", default="16", help="questions per batch (use 8 on a 24 GB GPU)")
    ap.add_argument("--samples", default="5", help="sampled answers per question")
    a = ap.parse_args()

    if a.check:
        gpu_check(a.batch, a.samples)
        return
    if a.stage == "test" and (ROOT / "results/cost/test").exists():
        sys.exit("STOP: results/cost/test already exists. The test split is run only once.")

    stamp = time.strftime("%Y-%m-%d_%H%M")
    (ROOT / "logs").mkdir(exist_ok=True)
    LOG = open(ROOT / f"logs/run_{stamp}.log", "a", encoding="utf-8")
    say(f"== Routing study run, {time.ctime()}, stage {a.stage}")
    check_models()
    run("-m", "pytest", "-q", "tests")

    if not a.no_gpu:
        os.environ.setdefault("ROUTER_DTYPE", "auto")
        say("== 1. Model answers, extra signals and sampled answers")
        make_answers(SPLITS, a.batch, a.samples)
        say("== 2. Measured latency (200 test questions, one at a time)")
        measure_latency()

    # The test split's labels are read only in the final test run.
    checked = ["train", "val", "test"] if a.stage == "test" else ["train", "val"]
    say(f"== 3. Check of each split: {' '.join(checked)}")
    for split in checked:
        run("scripts/inspect_cache.py", "--split", split)

    sets = list(SIGNAL_SETS)
    if all((ROOT / f"data/cache/small_{s}_temperature.jsonl").exists() for s in checked):
        sets += TEMPERATURE_SETS
    else:
        say("temperature signal not computed for every split: its signal sets are skipped")

    say(f"== 4. Missed-error analysis on {a.stage}")
    for objective in ["accuracy", "reward"]:
        run("scripts/run_error_analysis.py", "--stage", a.stage, "--signals", *sets, "--objective", objective)

    say(f"== 5. The signal, routing and cost studies on {a.stage}")
    run("scripts/run_signal_study.py", "--stage", a.stage)
    run("scripts/run_routing_study.py", "--stage", a.stage, "--signals", *sets)
    run("scripts/run_cost_study.py", "--stage", a.stage)

    say("== 6. Record the settings and package versions")
    shutil.copy(ROOT / "router/config.py", ROOT / f"logs/config_{stamp}.py")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (ROOT / f"logs/requirements_lock_{stamp}.txt").write_text(freeze)
    say(f"== Finished. Results in results/, log in logs/run_{stamp}.log")


if __name__ == "__main__":
    main()
