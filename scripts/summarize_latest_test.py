import pandas as pd
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SAVE_DIR = ROOT / "save"


def main() -> None:
    test_dirs = sorted(SAVE_DIR.glob("test_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not test_dirs:
        raise FileNotFoundError("No test_* directory found in save/")

    latest = test_dirs[0]
    makespan_file = next(latest.glob("makespan_*.xlsx"))
    time_file = next(latest.glob("time_*.xlsx"))

    makespan_df = pd.read_excel(makespan_file)
    time_df = pd.read_excel(time_file)

    print(f"test_dir: {latest.name}")
    print("makespan_mean:")
    for name, value in makespan_df.select_dtypes(include="number").mean().items():
        print(f"  {name}: {float(value):.2f}")

    print("time_mean:")
    for name, value in time_df.select_dtypes(include="number").mean().items():
        print(f"  {name}: {float(value):.3f}")


if __name__ == "__main__":
    main()
