import argparse
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
CONFIG_PATH = ROOT / "config.json"
MODEL_DIR = ROOT / "model"
RESULTS_DIR = ROOT / "results"


SCALE_TO_CONFIG = {
    "1005": "config_10x5_full.json",
    "1510": "config_15x10_full.json",
    "2005": "config_20x5_full.json",
    "2010": "config_20x10_full.json",
}

SCALE_TO_BASELINE = {
    "1005": "save_10_5.pt",
    "1510": "save_15_10.pt",
    "2005": "save_20_10.pt",
    "2010": "save_20_10.pt",
}


def copy_config(scale: str) -> Path:
    if scale not in SCALE_TO_CONFIG:
        raise ValueError(f"Unsupported scale: {scale}")
    src = CONFIG_DIR / SCALE_TO_CONFIG[scale]
    shutil.copy2(src, CONFIG_PATH)
    return src


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_config(cfg: dict) -> None:
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def prepare_model_dir(scale: str) -> Path:
    baseline_name = SCALE_TO_BASELINE[scale]
    baseline_path = RESULTS_DIR / baseline_name
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_path}")
    MODEL_DIR.mkdir(exist_ok=True)
    for pt_file in MODEL_DIR.glob("*.pt"):
        pt_file.unlink()
    target = MODEL_DIR / baseline_name
    shutil.copy2(baseline_path, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare config/model directory for one scale.")
    parser.add_argument("--scale", required=True, choices=sorted(SCALE_TO_CONFIG.keys()))
    parser.add_argument("--num-average", type=int, default=None,
                        help="Override test_paras.num_average in config.json")
    args = parser.parse_args()

    config_src = copy_config(args.scale)
    cfg = load_config()
    if args.num_average is not None:
        cfg["test_paras"]["num_average"] = args.num_average
        write_config(cfg)

    baseline_path = prepare_model_dir(args.scale)
    print(f"config: {config_src.name}")
    print(f"scale: {args.scale}")
    print(f"baseline: {baseline_path.name}")
    print(f"config_path: {CONFIG_PATH}")
    print(f"model_dir: {MODEL_DIR}")


if __name__ == "__main__":
    main()
