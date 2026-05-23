from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SAVE_DIR = ROOT / "save"
FIG_DIR = ROOT / "figures"


CURVES = [
    {
        "scale": "1005",
        "train_dir": "train_20260518_211704",
        "file": "training_ave_20260518_211704.xlsx",
        "title": "Training Curve on 10 x 5 Instances",
        "ylabel": "Makespan",
        "out": "training_curve_1005.png",
    },
    {
        "scale": "2005",
        "train_dir": "train_20260521_213215",
        "file": "training_ave_20260521_213215.xlsx",
        "title": "Training Curve on 20 x 5 Instances",
        "ylabel": "Makespan",
        "out": "training_curve_2005.png",
    },
]


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)

    for item in CURVES:
        xlsx_path = SAVE_DIR / item["train_dir"] / item["file"]
        df = pd.read_excel(xlsx_path)

        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
        ax.plot(df["iterations"], df["res"], color="#1f77b4", linewidth=1.6, label="Mean validation makespan")
        ax.set_title(item["title"])
        ax.set_xlabel("Iteration")
        ax.set_ylabel(item["ylabel"])
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
        ax.legend(frameon=False)
        fig.tight_layout()

        out_path = FIG_DIR / item["out"]
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
