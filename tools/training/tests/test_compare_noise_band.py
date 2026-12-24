import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compare_noise_band as band_tool
import pytest


def write_history(path, rows):
    keys = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def test_second_half_mean_uses_upper_half_of_timesteps():
    rows = [
        {"Progress/Total Timesteps": "0", "Reward": "100"},
        {"Progress/Total Timesteps": "40", "Reward": "100"},
        {"Progress/Total Timesteps": "50", "Reward": "2"},
        {"Progress/Total Timesteps": "100", "Reward": "4"},
    ]

    means = band_tool.second_half_means(rows, ["Reward"])

    assert means["Reward"] == 3


def test_second_half_mean_skips_empty_values_and_reports_missing_metrics():
    rows = [{"_step": "0", "Reward": "9"}, {"_step": "1", "Reward": ""}, {"_step": "2", "Reward": "5"}]

    means = band_tool.second_half_means(rows, ["Reward", "Absent"])

    assert means == {"Reward": 5, "Absent": None}


def test_band_floor_applies_when_seeds_agree():
    metric_band = {"min": 10.0, "max": 10.0, "mean": 10.0}

    verdict, distance = band_tool.classify(10.05, metric_band, tolerance=1.0, floor=0.01)
    assert verdict == "edge"
    assert distance == pytest.approx(0.5)
    assert band_tool.classify(10.3, metric_band, tolerance=1.0, floor=0.01)[0] == "outside"
    assert band_tool.classify(10.0, metric_band, tolerance=1.0, floor=0.01) == ("inside", 0.0)


def test_check_flags_outside_and_exits_nonzero(tmp_path):
    seeds = []
    for index, reward in enumerate([5.0, 5.2]):
        folder = tmp_path / f"seed{index}"
        folder.mkdir()
        write_history(folder / "history.csv", [{"Progress/Total Timesteps": "0", "Reward": "0"}, {"Progress/Total Timesteps": "10", "Reward": str(reward)}])
        seeds.append(str(folder))

    band_path = tmp_path / "band.json"
    assert band_tool.main(["make-band", *seeds, "--out", str(band_path), "--metrics", "Reward"]) == 0
    assert json.loads(band_path.read_text())["metrics"]["Reward"]["max"] == 5.2

    inside = tmp_path / "inside.csv"
    write_history(inside, [{"Progress/Total Timesteps": "0", "Reward": "0"}, {"Progress/Total Timesteps": "10", "Reward": "5.1"}])
    outside = tmp_path / "outside.csv"
    write_history(outside, [{"Progress/Total Timesteps": "0", "Reward": "0"}, {"Progress/Total Timesteps": "10", "Reward": "9"}])

    assert band_tool.main(["check", str(inside), "--band", str(band_path)]) == 0
    assert band_tool.main(["check", str(outside), "--band", str(band_path)]) == 1

    missing = tmp_path / "missing.csv"
    write_history(missing, [{"Progress/Total Timesteps": "0", "Other": "0"}, {"Progress/Total Timesteps": "10", "Other": "5.1"}])
    assert band_tool.main(["check", str(missing), "--band", str(band_path)]) == 1
