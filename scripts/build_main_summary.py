import pandas as pd
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SAVE_DIR = ROOT / "save"


EXPERIMENTS = [
    {
        "scale": "1005",
        "train_dir": "train_20260518_211704",
        "test_dir": "test_20260518_221735",
        "baseline": "save_10_5.pt",
        "ours": "save_best_10_5_890.pt",
    },
    {
        "scale": "1510",
        "train_dir": "train_20260520_160734",
        "test_dir": "test_20260520_195318",
        "baseline": "save_15_10.pt",
        "ours": "save_best_15_10_530.pt",
    },
    {
        "scale": "2005",
        "train_dir": "train_20260521_213215",
        "test_dir": "test_20260522_001110",
        "baseline": "save_20_5.pt",
        "ours": "save_best_20_5_260.pt",
    },
    {
        "scale": "2010",
        "train_dir": "train_20260522_011309",
        "test_dir": "test_20260522_100208",
        "baseline": "save_20_10.pt",
        "ours": "save_best_20_10_480.pt",
    },
]


def load_mean(path: Path) -> dict:
    df = pd.read_excel(path)
    return {k: float(v) for k, v in df.select_dtypes(include="number").mean().items()}


def main() -> None:
    rows = []
    for item in EXPERIMENTS:
        test_dir = SAVE_DIR / item["test_dir"]
        makespan_file = next(test_dir.glob("makespan_*.xlsx"))
        time_file = next(test_dir.glob("time_*.xlsx"))
        makespan_mean = load_mean(makespan_file)
        time_mean = load_mean(time_file)

        baseline = item["baseline"]
        ours = item["ours"]
        rows.append(
            {
                "scale": item["scale"],
                "train_dir": item["train_dir"],
                "test_dir": item["test_dir"],
                "baseline_ckpt": baseline,
                "baseline_makespan": round(makespan_mean[baseline], 2),
                "baseline_time_s": round(time_mean[baseline], 3),
                "ours_ckpt": ours,
                "ours_makespan": round(makespan_mean[ours], 2),
                "ours_time_s": round(time_mean[ours], 3),
                "gap_vs_baseline": round(makespan_mean[ours] - makespan_mean[baseline], 2),
            }
        )

    out_df = pd.DataFrame(rows)
    out_path = SAVE_DIR / "main_experiment_summary.xlsx"
    out_df.to_excel(out_path, index=False)
    print(out_df.to_string(index=False))
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
