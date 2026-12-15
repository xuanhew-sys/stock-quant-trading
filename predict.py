# -*- coding: utf-8 -*-
"""
第三阶段（2/2）：单股预测脚本。

对指定股票 + 截止日期，构造与训练一致的特征，加载模型输出三类概率，
并给出主要依据；三类概率接近时提示「判断不稳定」。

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

SIM_CN = {"sim_up": "上涨", "sim_down": "下跌", "sim_flat": "震荡"}
UNSTABLE_GAP = 0.10  # 前两类概率差小于该值视为「概率接近」


def build_basis(target, sim_vals, ref):
    """拼装「主要依据」列表：相似度 + 波动率 + 动量 + 人气。"""
    bases = []
    if sim_vals:
        closest = min(sim_vals, key=sim_vals.get)
        bases.append(f"与{SIM_CN[closest]}模板距离最小（{sim_vals[closest]:.2f}）")

    vol = target.get("volatility_20d")
    if pd.notna(vol) and ref.get("volatility_20d_median") is not None:
        level = "偏低" if vol < ref["volatility_20d_median"] else "偏高"
        bases.append(f"20日波动率 {vol:.3f}（{level}）")

    ret20 = target.get("ret_20d")
    if pd.notna(ret20):
        bases.append(f"近20日收益 {ret20:+.1%}（动量{'偏强' if ret20 >= 0 else '偏弱'}）")

    tr = target.get("turnover_rate")
    if pd.notna(tr) and ref.get("turnover_rate_median") is not None:
        level = "低于" if tr < ref["turnover_rate_median"] else "高于"
        bases.append(f"换手率 {tr:.2f}%（{level}样本中位）")

    return bases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="6 位股票代码，如 601088")
    ap.add_argument("--date", default=None, help="截止日期 YYYY-MM-DD，缺省取该股最后交易日")
    args = ap.parse_args()

    wide = pd.read_csv(WIDE_CSV, dtype={"code": str})
    wide["trade_date"] = pd.to_datetime(wide["trade_date"])
    centers, template_categories = load_patterns(PAT_JSON)

    with open(REPORT_FILE, encoding="utf-8") as f:
        report = json.load(f)
    feat_cols = report["feature_cols"]
    ref = report.get("feature_reference", {})

    wide, _ = build_features(wide, centers, template_categories)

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

    sim_vals = {c: float(target[c]) for c in SIM_CN if c in target and pd.notna(target[c])}
    bases = build_basis(target, sim_vals, ref)

    # 判断稳定性：三类概率均 < 0.5，或前两类概率接近 -> 提示不稳定
    sorted_prob = np.sort(prob)[::-1]
    top1, top2 = sorted_prob[0], sorted_prob[1]
    if top1 < 0.5:
        stability = "判断不稳定（三类概率均低于 0.5，请谨慎解读）"
    elif top1 - top2 < UNSTABLE_GAP:
        stability = "判断不稳定（前两类概率接近，请谨慎解读）"
    else:
        stability = "判断相对明确"

    print(f"股票: {args.code}   基准日: {target['trade_date'].date()}")
    print("预测区间: 未来 5 个交易日")
    print("三类概率 (涨/震荡/跌):")
    for c in sorted(CLASS_NAMES):
        print(f"  {CLASS_NAMES[c]}: {prob[c]:.4f}")
    print(f"判断: {CLASS_NAMES[pred_cls]}（{stability}）")
    if bases:
        print("主要依据: " + "、".join(bases))
    print("注: 本结果为课程实验中间结果，不构成投资建议。")


if __name__ == "__main__":
    main()
