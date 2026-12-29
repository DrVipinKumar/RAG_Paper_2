"""Single entry point.

python run_all.py --config configs/main.yaml [--stage all|download|experiments|analysis|paper]

`all` (default) does, in order:
  1. download and validate the datasets and models when missing (or corrupt),
  2. run the experiments, resuming from the last checkpoint after any stop,
  3. write the statistics tables and figures,
  4. build the final manuscript (.docx).

Interrupted runs are idempotent: running the same command again continues at
the last unfinished dataset / reader batch / generated answer / configuration.
"""
import argparse
import importlib.util
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _load_script(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare(cfg, log):
    """Downloads and validates the datasets, then the models."""
    log("checking datasets...")
    _load_script("prepare_data").ensure(Path(cfg["paths"]["data"]), log=log)
    log("checking models...")
    gen_model = str(cfg.get("generator", {}).get("model", ""))
    _load_script("download_models").ensure(Path(cfg["paths"]["models"]),
                                           generator_4b=("4B" in gen_model), log=log)


def build_paper(cfg, log, required=False):
    if importlib.util.find_spec("docx") is None or shutil.which("pandoc") is None:
        msg = "manuscript build needs python-docx and pandoc (pip install python-docx; install pandoc)"
        if required:
            raise RuntimeError(msg)
        log("WARNING: " + msg)
        return False
    build = ROOT / "paper" / "build.py"
    res = Path(cfg["paths"]["results"]).resolve()
    log("building the manuscript from " + str(res))
    subprocess.run([sys.executable, str(build), str(res)], check=True, cwd=str(ROOT / "paper"))
    out = ROOT / "paper" / "Chunking_Matters_Manuscript.docx"
    log("manuscript ready: " + str(out))
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--stage", default="all", choices=["all", "download", "experiments", "analysis", "paper"])
    ap.add_argument("--max-retries", type=int, default=3,
                    help="automatic restarts after an unexpected stop within this invocation (default 3)")
    ap.add_argument("--retry-delay", type=float, default=10.0, help="seconds to wait before a restart")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)

    if a.stage in ("all", "download"):
        prepare(cfg, log)
        if a.stage == "download":
            sys.exit(0)

    attempts = max(1, a.max_retries + 1)
    for attempt in range(1, attempts + 1):
        try:
            if a.stage in ("all", "experiments"):
                from chunkrag.experiment import Run
                Run(cfg, log).all()
            if a.stage in ("all", "analysis"):
                from chunkrag import analysis, figures
                analysis.run(cfg, log)
                figures.run(cfg, log)
            break
        except KeyboardInterrupt:
            log("interrupted. Progress is checkpointed; run the same command again to resume.")
            sys.exit(130)
        except Exception:
            traceback.print_exc()
            if attempt >= attempts:
                log(f"failed after {attempt} attempt(s). Finished steps are saved; run again to resume.")
                raise
            log(f"stopped unexpectedly on attempt {attempt}/{attempts}; resuming from the last checkpoint in {a.retry_delay:g}s")
            time.sleep(a.retry_delay)

    if a.stage in ("all", "paper"):
        build_paper(cfg, log, required=(a.stage == "paper"))
