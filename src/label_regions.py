# -*- coding: utf-8 -*-
"""
第二阶段（2/3）：区间标注 —— 未来 5 日收益三分类，生成 wide.csv。

规则（任务书附录 C（一））：
    对任一交易日 t：r5 = C(t+5) / C(t) - 1
    r5 >= +3% 判上涨(1)，r5 <= -3% 判下跌(-1)，其余判震荡(0)。
    停牌日不计入交易日（直接用 kline 的有交易序列按行 shift）；
    t+5 超出数据末端的样本无法标注，记 NaN 而非填零。

输出 data/processed/wide.csv = panel.csv 追加 future_ret + label。

用法：
  python src/label_regions.py
"""
import os

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

PANEL_CSV = os.path.join(ROOT, CFG["output"]["panel"])
KL_CSV = os.path.join(ROOT, CFG["output"]["kline"])
WIDE_CSV = os.path.join(ROOT, CFG["output"]["wide"])

START = pd.Timestamp(CFG["stage2"]["start"])
END = pd.Timestamp(CFG["stage2"]["end"])
HORIZON = CFG["stage2"]["label"]["horizon"]
UP = CFG["stage2"]["label"]["up"]
DOWN = CFG["stage2"]["label"]["down"]


def main():
    panel = pd.read_csv(PANEL_CSV, dtype={"code": str})
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])

    # 标签只在有交易的日期上计算（避免停牌错位）
    kl = pd.read_csv(KL_CSV, dtype={"code": str})
    kl["date"] = pd.to_datetime(kl["date"])
    kl = kl[(kl["date"] >= START) & (kl["date"] <= END)].copy()
    kl = kl.sort_values(["code", "date"])
    kl["future_close"] = kl.groupby("code")["close"].shift(-HORIZON)
    kl["future_ret"] = kl["future_close"] / kl["close"] - 1
    kl["label"] = np.where(kl["future_ret"] > UP, 1,
                           np.where(kl["future_ret"] < DOWN, -1, 0))
    kl.loc[kl["future_close"].isna(), "label"] = np.nan  # 区间末 N 日无未来价

    wide = panel.merge(kl[["code", "date", "future_ret", "label"]],
                       left_on=["code", "trade_date"],
                       right_on=["code", "date"], how="left").drop(columns="date")

    wide["trade_date"] = wide["trade_date"].dt.strftime("%Y-%m-%d")
    out_cols = list(panel.columns) + ["future_ret", "label"]
    out_cols = [c for c in out_cols if c != "trade_date"]  # 避免重复列名
    wide = wide.sort_values(["code", "trade_date"]).reset_index(drop=True)

    # 显式按列排序落盘
    final_cols = ["code", "trade_date", "open", "high", "low", "close",
                  "raw_close", "adj_factor", "vol", "amount",
                  "turnover_rate", "amount_pct", "volume_ratio",
                  "roe", "revenue_yoy", "profit_yoy", "debt_ratio",
                  "gross_margin", "eps", "ann_date", "future_ret", "label"]
    wide = wide[final_cols]
    wide.to_csv(WIDE_CSV, index=False)

    # ---- 自检 ----
    n_valid = int(wide["label"].notna().sum())
    dup = wide.duplicated(subset=["code", "trade_date"]).sum()
    print("=== 区间标注自检 ===")
    print(f"总行数: {len(wide)}   主键重复: {dup}")
    print(f"有效建模样本（label 非空）: {n_valid}")
    print("标签分布（label: 1涨 / 0震荡 / -1跌）:")
    print(wide["label"].value_counts(dropna=False).sort_index().to_string())
    print(f"\n输出：{WIDE_CSV}")


if __name__ == "__main__":
    main()
