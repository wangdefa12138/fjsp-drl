"""
批量测试脚本：自动切换 config / checkpoint / 数据集，跑 test.py，汇总结果。

用法：
    python batch_test.py                          # 测试所有作者 checkpoint × 所有规模
    python batch_test.py --scales 1005 2005       # 只测指定规模
    python batch_test.py --models results/*.pt    # 只测指定模型
    python batch_test.py --num_ins 10             # 每个规模只跑前 N 个实例（快速验证）
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import pandas as pd


def load_config(path="./config.json"):
    with open(path, "r") as f:
        return json.load(f)


def save_config(cfg, path="./config.json"):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def find_latest_test_dir():
    dirs = sorted(glob.glob("save/test_*"))
    return dirs[-1] if dirs else None


def parse_makespan(test_dir):
    files = glob.glob(os.path.join(test_dir, "makespan_*.xlsx"))
    if not files:
        return None
    df = pd.read_excel(files[0])
    cols = [c for c in df.columns if c != "file_name"]
    results = {}
    for c in cols:
        vals = df[c].dropna().values
        results[c] = {
            "mean": round(float(vals.mean()), 2),
            "min": int(vals.min()),
            "max": int(vals.max()),
            "std": round(float(vals.std()), 2),
            "n": len(vals),
        }
    return results


def run_one_test(data_path, model_files, num_ins):
    """修改 config，清空 model/，复制 checkpoint，跑 test.py，返回结果。"""
    cfg = load_config()
    # 从 data_path 推断 scale 参数
    scale = data_path
    sample = data_path.split("_")[0] if "_" in data_path else data_path
    # 读取第一个实例获取 num_jobs / num_mas
    data_dir = f"./data_test/{data_path}/"
    first_file = sorted(os.listdir(data_dir))[0]
    with open(os.path.join(data_dir, first_file)) as f:
        header = f.readline().strip().split()
        num_jobs, num_mas = int(header[0]), int(header[1])

    cfg["env_paras"]["num_jobs"] = num_jobs
    cfg["env_paras"]["num_mas"] = num_mas
    cfg["test_paras"]["data_path"] = data_path
    cfg["test_paras"]["num_ins"] = num_ins
    save_config(cfg)

    # 清空 model/，复制目标 checkpoint
    model_dir = "./model"
    for f in os.listdir(model_dir):
        if f.endswith(".pt"):
            os.remove(os.path.join(model_dir, f))
    for mf in model_files:
        shutil.copy2(mf, model_dir)

    # 运行 test.py
    print(f"\n{'='*60}")
    print(f"  Scale: {data_path}  ({num_jobs}j x {num_mas}m)")
    print(f"  Models: {[os.path.basename(m) for m in model_files]}")
    print(f"  Num instances: {num_ins}")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "test.py"],
        capture_output=True,
        text=True,
    )
    elapsed = time.time() - t0
    print(result.stdout)
    if result.returncode != 0:
        print("STDERR:", result.stderr)
        return None, elapsed

    test_dir = find_latest_test_dir()
    return parse_makespan(test_dir), elapsed


def main():
    parser = argparse.ArgumentParser(description="FJSP-DRL batch test")
    parser.add_argument("--scales", nargs="*", default=None,
                        help="Test scales, e.g. 1005 2005. Default: all")
    parser.add_argument("--models", nargs="*", default=None,
                        help="Model .pt files. Default: all in results/")
    parser.add_argument("--num_ins", type=int, default=100,
                        help="Number of instances per scale (default 100)")
    args = parser.parse_args()

    all_scales = ["1005", "2005", "1510", "2010", "3010", "4010"]
    scales = args.scales if args.scales else all_scales

    if args.models:
        model_files = args.models
    else:
        model_files = sorted(glob.glob("results/*.pt"))

    if not model_files:
        print("No model files found in results/")
        sys.exit(1)

    print(f"Models: {[os.path.basename(m) for m in model_files]}")
    print(f"Scales: {scales}")
    print(f"Instances per scale: {args.num_ins}")

    # 汇总表
    summary_rows = []
    total_start = time.time()

    for scale in scales:
        data_dir = f"./data_test/{scale}/"
        if not os.path.isdir(data_dir):
            print(f"Skip {scale}: directory not found")
            continue

        # 单模型逐个跑（test.py 要求 model/ 中放待测模型）
        for mf in model_files:
            model_name = os.path.splitext(os.path.basename(mf))[0]
            results, elapsed = run_one_test(scale, [mf], args.num_ins)
            if results:
                for ckpt_name, stats in results.items():
                    summary_rows.append({
                        "scale": scale,
                        "checkpoint": ckpt_name,
                        "mean": stats["mean"],
                        "min": stats["min"],
                        "max": stats["max"],
                        "std": stats["std"],
                        "n": stats["n"],
                        "time_s": round(elapsed, 1),
                    })

    total_elapsed = time.time() - total_start

    # 保存汇总
    summary_df = pd.DataFrame(summary_rows)
    ts = time.strftime("%Y%m%d_%H%M%S")
    summary_path = f"save/batch_summary_{ts}.xlsx"
    os.makedirs("save", exist_ok=True)
    summary_df.to_excel(summary_path, index=False)

    print(f"\n{'='*60}")
    print(f"  BATCH TEST COMPLETE  ({total_elapsed:.0f}s total)")
    print(f"{'='*60}")
    print(summary_df.to_string(index=False))
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
