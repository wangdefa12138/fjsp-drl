import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
RESULTS_DIR = ROOT / "results"
SAVE_DIR = ROOT / "save"


SCALE_TO_BASELINE = {
    "1005": "save_10_5.pt",
    "1510": "save_15_10.pt",
    "2005": "save_20_10.pt",
    "2010": "save_20_10.pt",
}


def latest_train_dir() -> Path:
    train_dirs = sorted(SAVE_DIR.glob("train_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not train_dirs:
        raise FileNotFoundError("No train_* directory found in save/")
    return train_dirs[0]


def latest_best_checkpoint(train_dir: Path, scale: str) -> Path:
    if scale == "1005":
        pattern = "save_best_10_5_*.pt"
    elif scale == "1510":
        pattern = "save_best_15_10_*.pt"
    elif scale == "2005":
        pattern = "save_best_20_5_*.pt"
    elif scale == "2010":
        pattern = "save_best_20_10_*.pt"
    else:
        raise ValueError(f"Unsupported scale: {scale}")

    ckpts = sorted(train_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint matching {pattern} in {train_dir}")
    return ckpts[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare model/ with baseline + latest trained checkpoint.")
    parser.add_argument("--scale", required=True, choices=sorted(SCALE_TO_BASELINE.keys()))
    parser.add_argument("--train-dir", default=None, help="Optional explicit train_* directory name")
    args = parser.parse_args()

    train_dir = (SAVE_DIR / args.train_dir) if args.train_dir else latest_train_dir()
    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    baseline_name = SCALE_TO_BASELINE[args.scale]
    baseline_path = RESULTS_DIR / baseline_name
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_path}")

    best_ckpt = latest_best_checkpoint(train_dir, args.scale)

    MODEL_DIR.mkdir(exist_ok=True)
    for pt_file in MODEL_DIR.glob("*.pt"):
        pt_file.unlink()

    shutil.copy2(baseline_path, MODEL_DIR / baseline_path.name)
    shutil.copy2(best_ckpt, MODEL_DIR / best_ckpt.name)

    print(f"train_dir: {train_dir.name}")
    print(f"baseline: {baseline_path.name}")
    print(f"trained: {best_ckpt.name}")
    print(f"model_dir: {MODEL_DIR}")


if __name__ == "__main__":
    main()
