"""Rebuild every number and figure in reports/ from scratch.

    python scripts/run_all.py            # about 20 minutes on a 2-core laptop
    python scripts/run_all.py --no-gru   # skip the BiGRU, about 8 minutes
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    print("\n>>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True,
                   env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})


def main():
    no_gru = "--no-gru" in sys.argv
    run("scripts/fetch_data.py")
    run("scripts/prepare_data.py")
    run("scripts/run_sentiment.py", *(["--no-gru"] if no_gru else []))
    run("scripts/run_cross_domain.py")
    run("scripts/run_absa.py")
    run("scripts/run_insights.py")
    run("scripts/make_figures.py")
    run("-m", "csa", "train")


if __name__ == "__main__":
    main()
