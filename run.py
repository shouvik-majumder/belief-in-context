"""Entry point. Runs the stages of the reproduction in order for one model.

    python run.py --model Qwen/Qwen3.5-4B --stage all
    python run.py --stage collect --scope all          # all 40 HMMs instead of the 4 representatives
    python run.py --stage smoke                        # pipeline check on one short sequence

Stages: smoke (scripts/00_smoke.py), collect (01_collect.py), intervene (02_intervene.py),
summarize (03_summarize.py), all (collect, intervene, summarize). Options other than --stage are
passed to the stage scripts.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {"collect": "01_collect", "intervene": "02_intervene", "summarize": "03_summarize"}


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description="Belief state geometry in context: reproduction entry point")
    ap.add_argument("--stage", choices=["smoke", *STAGES, "all"], default="all")
    args, rest = ap.parse_known_args()
    if args.stage == "smoke":
        sys.argv = ["00_smoke.py", *rest]
        load("00_smoke")
        return
    order = list(STAGES) if args.stage == "all" else [args.stage]
    summarize_args = [a for i, a in enumerate(rest)
                      if a in ("--model", "--out") or (i > 0 and rest[i - 1] in ("--model", "--out"))]
    for stage in order:
        load(STAGES[stage]).main(summarize_args if stage == "summarize" else rest)


if __name__ == "__main__":
    main()
