# -*- coding: utf-8 -*-
"""
第三阶段（2/2）：单股预测脚本。

对指定股票 + 截止日期，构造与训练一致的特征，加载模型输出三类概率。
用法：
  python predict.py --code 601088 [--date 2025-12-31]
  --date 省略时取该股最后一个交易日；给定日期若非交易日，自动回退到该股
  trade_date <= 给定日期的最近一个交易日。
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml
import lightgbm as lgb

from train_model import build_features, load_patterns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

WIDE_CSV = os.path.join(BASE_DIR, CFG["output"]["wide"])
PAT_JSON = os.path.join(BASE_DIR, CFG["output"]["patterns"])
MODEL_FILE = os.path.join(BASE_DIR, CFG["stage3"]["model_file"])
REPORT_FILE = os.path.join(BASE_DIR, CFG["stage3"]["report_file"])

# mapped 类别号 -> 中文（与 train_model.LABEL_MAP: -1->0, 0->1, 1->2 一致）
CLASS_NAMES = {0: "跌", 1: "震荡", 2: "涨"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="6 位股票代码，如 601088")
    ap.add_argument("--date", default=None, help="截止日期 YYYY-MM-DD，缺省取该股最后交易日")
    args = ap.parse_args()

    wide = pd.read_csv(WIDE_CSV, dtype={"code": str})
    wide["trade_date"] = pd.to_datetime(wide["trade_date"])
    centers = load_patterns(PAT_JSON)

    with open(REPORT_FILE, encoding="utf-8") as f:
        report = json.load(f)
    feat_cols = report["feature_cols"]

    wide, _ = build_features(wide, centers)

    sub = wide[wide["code"] == args.code].sort_values("trade_date")
    if sub.empty:
        raise SystemExit(f"股票 {args.code} 不在股票池中（见 stock_pool.csv）")

    if args.date is None:
        target = sub.iloc[-1]
    else:
        t = pd.Timestamp(args.date)
        sub_le = sub[sub["trade_date"] <= t]
        if sub_le.empty:
            raise SystemExit(f"{args.code} 在 {args.date} 之前无交易数据")
        target = sub_le.iloc[-1]

    X = target[feat_cols].to_numpy(dtype=float).reshape(1, -1)
    with open(MODEL_FILE, encoding="utf-8") as f:
        model_str = f.read()
    booster = lgb.Booster(model_str=model_str)
    prob = booster.predict(X)[0]  # (3,) 三类概率
    pred_cls = int(np.argmax(prob))

    print(f"股票: {args.code}   截止交易日: {target['trade_date'].date()}")
    print("三类概率 (跌/震荡/涨):")
    for c in sorted(CLASS_NAMES):
        print(f"  {CLASS_NAMES[c]}: {prob[c]:.4f}")
    print(f"预测类别: {CLASS_NAMES[pred_cls]}")
    print("注: 本结果为课程实验中间结果，不构成投资建议。")


if __name__ == "__main__":
    main()
