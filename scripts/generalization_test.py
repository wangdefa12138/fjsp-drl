import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"
MODEL_DIR = ROOT / "model"
SAVE_DIR = ROOT / "save"
RESULTS_DIR = ROOT / "results"


MODEL_SOURCES = [
    ("author", "save_10_5.pt", RESULTS_DIR / "save_10_5.pt"),
    ("author", "save_15_10.pt", RESULTS_DIR / "save_15_10.pt"),
    ("author", "save_20_5.pt", RESULTS_DIR / "save_20_5.pt"),
    ("author", "save_20_10.pt", RESULTS_DIR / "save_20_10.pt"),
    ("ours", "save_best_10_5_890.pt", SAVE_DIR / "train_20260518_211704" / "save_best_10_5_890.pt"),
    ("ours", "save_best_15_10_530.pt", SAVE_DIR / "train_20260520_160734" / "save_best_15_10_530.pt"),
    ("ours", "save_best_20_5_260.pt", SAVE_DIR / "train_20260521_213215" / "save_best_20_5_260.pt"),
    ("ours", "save_best_20_10_480.pt", SAVE_DIR / "train_20260522_011309" / "save_best_20_10_480.pt"),
]


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: dict) -> None:
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def find_latest_test_dir() -> Optional[Path]:
    dirs = sorted(SAVE_DIR.glob("test_*"), key=lambda p: p.stat().st_mtime)
    return dirs[-1] if dirs else None


def set_scale(scale: str) -> None:
    cfg = load_config()
    data_dir = ROOT / "data_test" / scale
    first_file = sorted(data_dir.iterdir())[0]
    with first_file.open("r", encoding="utf-8") as f:
        num_jobs, num_mas = map(int, f.readline().strip().split()[:2])

    cfg["env_paras"]["num_jobs"] = num_jobs
    cfg["env_paras"]["num_mas"] = num_mas
    cfg["test_paras"]["data_path"] = scale
    cfg["test_paras"]["num_ins"] = 100
    save_config(cfg)


def prepare_model(model_path: Path) -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    for pt_file in MODEL_DIR.glob("*.pt"):
        pt_file.unlink()
    shutil.copy2(model_path, MODEL_DIR / model_path.name)


def parse_results(test_dir: Path, checkpoint: str) -> dict:
    makespan_file = next(test_dir.glob("makespan_*.xlsx"))
    time_file = next(test_dir.glob("time_*.xlsx"))
    makespan_df = pd.read_excel(makespan_file)
    time_df = pd.read_excel(time_file)
    makespan = makespan_df[checkpoint].dropna()
    runtime = time_df[checkpoint].dropna()
    return {
        "mean": round(float(makespan.mean()), 2),
        "min": int(makespan.min()),
        "max": int(makespan.max()),
        "std": round(float(makespan.std()), 2),
        "n": int(makespan.shape[0]),
        "time_s": round(float(runtime.mean()), 3),
    }


def run_one(scale: str, source: str, checkpoint: str, model_path: Path) -> Optional[dict]:
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    set_scale(scale)
    prepare_model(model_path)
    before = find_latest_test_dir()
    started = time.time()
    result = subprocess.run([sys.executable, "test.py"], cwd=ROOT, capture_output=True, text=True)
    elapsed = round(time.time() - started, 1)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        return None

    after = find_latest_test_dir()
    if after is None or after == before:
        raise RuntimeError(f"No new test directory detected for {checkpoint} on {scale}")

    stats = parse_results(after, checkpoint)
    stats.update(
        {
            "scale": scale,
            "checkpoint": checkpoint,
            "source": source,
            "test_dir": after.name,
            "wall_time_s": elapsed,
        }
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generalization tests for trained and author checkpoints.")
    parser.add_argument("--scales", nargs="*", default=["3010", "4010"])
    parser.add_argument("--start-checkpoint", default=None,
                        help="Optional checkpoint name to start from, inclusive")
    args = parser.parse_args()

    rows = []
    start_enabled = args.start_checkpoint is None
    for scale in args.scales:
        for source, checkpoint, path in MODEL_SOURCES:
            if not start_enabled:
                if checkpoint == args.start_checkpoint:
                    start_enabled = True
                else:
                    continue
            print(f"\n=== scale={scale} checkpoint={checkpoint} source={source} ===")
            stats = run_one(scale, source, checkpoint, path)
            if stats is not None:
                rows.append(stats)
                print(stats)

    summary_df = pd.DataFrame(rows)
    out_path = SAVE_DIR / "generalization_summary.xlsx"
    summary_df.to_excel(out_path, index=False)
    print("\nGeneralization summary:")
    print(summary_df.to_string(index=False))
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
