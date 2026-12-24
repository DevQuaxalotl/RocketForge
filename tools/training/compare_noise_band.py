"""
compare_noise_band.py — Check a training run's metrics against a recorded noise band.

A noise band is the spread of second-half means across baseline runs that differ only in seed.
A later run whose second-half mean sits well outside that spread is a suspect change in learning or speed.

Usage:
    python tools/training/compare_noise_band.py make-band <run>... --out band.json [--metrics M ...]
    python tools/training/compare_noise_band.py check <run>... --band band.json [--tolerance 1.0]

Each <run> is a folder written by pull_wandb_run.py (holding history.csv), a history.csv path,
or a W&B run path (entity/project/run_id), which is pulled with pull_wandb_run.py first.

Second-half mean: the mean over rows in the upper half of the run's timestep range
("Progress/Total Timesteps", else "_step"), with empty and non-numeric values skipped.

check prints one row per metric and run, and a verdict:
    inside   within the band's [min, max]
    edge     outside it by at most tolerance x the band's spread
    outside  further out than that
    missing  the run has no value for a metric the band covers
The spread is max - min, but never less than --floor (default 1%) of the band's mean,
so a band from two near-identical seeds isn't zero-wide.
Exit code: 0 when every metric is inside or at the edge, 1 when one is outside or missing, 2 for usage errors.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_METRICS = [
    "Rewards/Average Step Reward",
    "Critic/Explained Variance 1v1",
    "Critic/Explained Variance 2v2",
    "Critic/Explained Variance 3v3",
    "Critic/Loss",
    "Policy/KL Divergence",
    "Policy/Entropy",
    "Policy/Clip Fraction",
    "Progress/Steps Per Second",
    "Progress/Collection Steps Per Second",
    "Progress/Consumption Steps Per Second",
]

PULL_SCRIPT = Path(__file__).with_name("pull_wandb_run.py")


# ---------------------------------------------------------------------------
# Pure computation — no I/O, unit-tested
# ---------------------------------------------------------------------------

def _number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def second_half_means(rows, metrics):
    """Mean of each metric over rows in the upper half of the run's timestep range; None when it has no values there."""
    step_key = "Progress/Total Timesteps" if rows and "Progress/Total Timesteps" in rows[0] else "_step"
    steps = [_number(row.get(step_key)) for row in rows]
    known = [step for step in steps if step is not None]
    if not known:
        return {metric: None for metric in metrics}

    midpoint = (min(known) + max(known)) / 2
    upper_rows = [row for row, step in zip(rows, steps) if step is not None and step >= midpoint]

    means = {}
    for metric in metrics:
        values = [value for value in (_number(row.get(metric)) for row in upper_rows) if value is not None]
        means[metric] = sum(values) / len(values) if values else None
    return means


def make_band(run_means, run_labels):
    """A band from several runs' second-half means: per metric, every run's value and their min, max and mean."""
    band = {"runs": list(run_labels), "metrics": {}}
    metrics = sorted({metric for means in run_means for metric in means})
    for metric in metrics:
        values = [means.get(metric) for means in run_means]
        present = [value for value in values if value is not None]
        if not present:
            continue
        band["metrics"][metric] = {
            "values": values,
            "min": min(present),
            "max": max(present),
            "mean": sum(present) / len(present),
        }
    return band


def classify(value, metric_band, tolerance, floor):
    """(verdict, distance) where distance is how far outside [min, max] the value is, in band spreads (0 inside)."""
    low, high, mean = metric_band["min"], metric_band["max"], metric_band["mean"]
    spread = max(high - low, floor * abs(mean))
    if low <= value <= high:
        return "inside", 0.0

    gap = low - value if value < low else value - high
    distance = gap / spread if spread > 0 else math.inf
    return ("edge" if distance <= tolerance else "outside"), distance


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def resolve_history(ref, pull_folder):
    """Path of a run's history.csv: a folder or csv on disk, or a W&B run path pulled into pull_folder."""
    path = Path(ref)
    if path.is_dir() and (path / "history.csv").exists():
        return path / "history.csv"
    if path.is_file():
        return path

    out = Path(pull_folder) / ref.replace("/", "_")
    result = subprocess.run([sys.executable, str(PULL_SCRIPT), ref, "--out", str(out)])
    if result.returncode != 0 or not (out / "history.csv").exists():
        raise SystemExit(f"could not read run {ref!r}: not a history.csv, a folder holding one, or a pullable W&B run")
    return out / "history.csv"


def read_rows(history_path):
    with open(history_path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_runs(refs, metrics):
    with tempfile.TemporaryDirectory() as pull_folder:
        return [second_half_means(read_rows(resolve_history(ref, pull_folder)), metrics) for ref in refs]


def format_number(value):
    return "--" if value is None else f"{value:.6g}"


def run_make_band(args):
    metrics = args.metrics or DEFAULT_METRICS
    band = make_band(load_runs(args.runs, metrics), args.runs)
    missing = [metric for metric in metrics if metric not in band["metrics"]]

    Path(args.out).write_text(json.dumps(band, indent=2), encoding="utf-8")
    print(f"Wrote a band of {len(band['metrics'])} metric(s) from {len(args.runs)} run(s) to {args.out}")
    for metric in missing:
        print(f"  no values for {metric}")
    return 0


def run_check(args):
    band = json.loads(Path(args.band).read_text(encoding="utf-8"))
    metrics = list(band["metrics"])
    failed = False

    print(f"{'metric':<40} {'run':<24} {'band min':>11} {'band max':>11} {'value':>11}  verdict")
    for ref, means in zip(args.runs, load_runs(args.runs, metrics)):
        for metric in metrics:
            metric_band = band["metrics"][metric]
            value = means.get(metric)
            if value is None:
                verdict = "missing"
                failed = True
            else:
                verdict, distance = classify(value, metric_band, args.tolerance, args.floor)
                if verdict != "inside":
                    verdict += f" ({distance:.2f} spreads)"
                failed |= verdict.startswith("outside")

            print(f"{metric:<40} {ref[-24:]:<24} {format_number(metric_band['min']):>11} {format_number(metric_band['max']):>11} "
                  f"{format_number(value):>11}  {verdict}")

    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser("make-band", help="record a band from baseline runs")
    make.add_argument("runs", nargs="+")
    make.add_argument("--out", required=True)
    make.add_argument("--metrics", nargs="+")

    check = commands.add_parser("check", help="compare runs against a band")
    check.add_argument("runs", nargs="+")
    check.add_argument("--band", required=True)
    check.add_argument("--tolerance", type=float, default=1.0, help="spreads outside the band still called edge (default 1.0)")
    check.add_argument("--floor", type=float, default=0.01, help="smallest spread, as a fraction of the band mean (default 0.01)")

    args = parser.parse_args(argv)
    return run_make_band(args) if args.command == "make-band" else run_check(args)


if __name__ == "__main__":
    sys.exit(main())
