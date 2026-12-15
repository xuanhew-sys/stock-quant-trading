# -*- coding: utf-8 -*-
"""
第二阶段（1/2）：构造「股票—交易日」宽表 wide.csv。

职责：
  - 统一裁剪到实验区间 [2018-01-01, 2025-12-31]（消除阶段一起点/终点差异）
  - 以 kline 全部 date 的并集为交易日历，构造 (code, trade_date) 完整框架
    （停牌日保留该交易日、特征记 NaN，符合「股票—交易日宽表」）
  - 财务按公告日 ann_date 前向对齐（asof backward），去掉未来函数
  - 标签：未来 N 日收益（默认 5 交易日）三分类 —— 涨(>+3%)/震荡/跌(<-3%)
  - 剔除前复权价异常的负价样本（神华 601088）

输出 wide.csv 字段（每行一个股票-交易日）：
  code, trade_date, open, high, low, close, raw_close, adj_factor, vol, amount,
  turnover_rate, amount_pct, volume_ratio,
  roe, revenue_yoy, profit_yoy, debt_ratio, gross_margin, eps, ann_date,
  future_ret, label
  主键 (code, trade_date)；ann_date 为该样本实际所用财报的公告日（用于自检无未来函数）。

用法：
  python build_wide.py
"""
import os

import numpy as np
import pandas as pd
import yaml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

KL_CSV = os.path.join(BASE_DIR, CFG["output"]["kline"])
FIN_CSV = os.path.join(BASE_DIR, CFG["output"]["finance"])
SENT_CSV = os.path.join(BASE_DIR, CFG["output"]["sentiment"])
WIDE_CSV = os.path.join(BASE_DIR, CFG["output"]["wide"])

START = pd.Timestamp(CFG["stage2"]["start"])
END = pd.Timestamp(CFG["stage2"]["end"])
HORIZON = CFG["stage2"]["label"]["horizon"]
UP = CFG["stage2"]["label"]["up"]
DOWN = CFG["stage2"]["label"]["down"]

FIN_COLS = ["roe", "revenue_yoy", "profit_yoy", "debt_ratio", "gross_margin", "eps"]


def _in_range(s):
    return (s >= START) & (s <= END)


def main():
    # ---- 1. 读三表并裁剪 ----
    kl = pd.read_csv(KL_CSV, dtype={"code": str})
    kl["date"] = pd.to_datetime(kl["date"])
    kl = kl[_in_range(kl["date"])].copy()

    sent = pd.read_csv(SENT_CSV, dtype={"code": str})
    sent["trade_date"] = pd.to_datetime(sent["trade_date"])
    sent = sent[_in_range(sent["trade_date"])].copy()

    fin = pd.read_csv(FIN_CSV, dtype={"code": str})
    fin["ann_date"] = pd.to_datetime(fin["ann_date"])
    fin["end_date"] = pd.to_datetime(fin["end_date"])
    # 只用实验区间内可用的财报（公告日 <= 区间末），公告日缺失的财报无法安全对齐，剔除
    fin = fin[fin["ann_date"] <= END].dropna(subset=["ann_date"]).copy()
    # 同一 (code, ann_date) 可能出现多个报告期同日公告，保留报告期末最新一期
    fin = fin.sort_values(["code", "ann_date", "end_date"]).drop_duplicates(
        subset=["code", "ann_date"], keep="last")

    # ---- 2. 交易日历 + 完整框架（股票 x 交易日）----
    calendar = pd.DataFrame({"trade_date": np.sort(kl["date"].unique())})
    codes = pd.DataFrame({"code": np.sort(kl["code"].unique())})
    wide = codes.merge(calendar, how="cross")  # 停牌日保留，特征为 NaN

    # ---- 3. 合并 K 线特征（前复权价 + 原始价 + 复权因子）----
    kl_feat = kl[["code", "date", "open", "high", "low", "close",
                  "vol", "amount", "raw_close", "adj_factor"]]
    wide = wide.merge(kl_feat, left_on=["code", "trade_date"],
                      right_on=["code", "date"], how="left").drop(columns="date")

    # 剔除前复权价异常的负价样本（神华 601088，约 14 行）
    neg_before = int(((wide["adj_factor"] <= 0) | (wide["raw_close"] <= 0)).sum())
    wide = wide[~((wide["adj_factor"] <= 0) | (wide["raw_close"] <= 0))].copy()

    # ---- 4. 合并人气特征 ----
    wide = wide.merge(sent, on=["code", "trade_date"], how="left")

    # ---- 5. 财务按公告日前向对齐（去未来函数）----
    # 注：pandas 3.x 的 merge_asof 带 by 时会对整个 on 列做全局单调检查，
    #     与「按股票分组前向对齐」的需求冲突，故改为按 code 分组、单组 merge_asof。
    wide = wide.sort_values(["code", "trade_date"]).reset_index(drop=True)
    right = fin[["code", "ann_date"] + FIN_COLS].sort_values(["code", "ann_date"])

    parts = []
    for code, g in wide.groupby("code", sort=False):
        r = right[right["code"] == code][["ann_date"] + FIN_COLS]
        if r.empty:
            for c in FIN_COLS:
                g[c] = np.nan
            g["ann_date"] = pd.NaT
            parts.append(g)
            continue
        mg = pd.merge_asof(
            g.reset_index(drop=True), r.reset_index(drop=True),
            left_on="trade_date", right_on="ann_date", direction="backward",
        )
        parts.append(mg)
    wide = pd.concat(parts, ignore_index=True)

    # ---- 6. 标签：未来 N 日收益三分类（仅在有交易的日期上计算，避免停牌错位）----
    kl = kl.sort_values(["code", "date"])
    kl["future_close"] = kl.groupby("code")["close"].shift(-HORIZON)
    kl["future_ret"] = kl["future_close"] / kl["close"] - 1
    kl["label"] = np.where(kl["future_ret"] > UP, 1,
                           np.where(kl["future_ret"] < DOWN, -1, 0))
    kl.loc[kl["future_close"].isna(), "label"] = np.nan  # 区间末 N 日无未来价，标签不可用

    wide = wide.merge(kl[["code", "date", "future_ret", "label"]],
                      left_on=["code", "trade_date"],
                      right_on=["code", "date"], how="left").drop(columns="date")

    # ---- 7. 落盘（日期统一 YYYY-MM-DD，按主键排序）----
    wide["trade_date"] = wide["trade_date"].dt.strftime("%Y-%m-%d")
    wide["ann_date"] = wide["ann_date"].dt.strftime("%Y-%m-%d")
    out_cols = ["code", "trade_date", "open", "high", "low", "close",
                "raw_close", "adj_factor", "vol", "amount",
                "turnover_rate", "amount_pct", "volume_ratio",
                "roe", "revenue_yoy", "profit_yoy", "debt_ratio",
                "gross_margin", "eps", "ann_date", "future_ret", "label"]
    wide = wide.sort_values(["code", "trade_date"])[out_cols]
    wide.to_csv(WIDE_CSV, index=False)

    # ---- 8. 自检 ----
    nn = len(wide)
    n_code = wide["code"].nunique()
    dup = wide.duplicated(subset=["code", "trade_date"]).sum()
    n_valid = int(wide["label"].notna().sum())
    # 无未来函数：实际所用财报公告日不得晚于交易日
    leak = int((wide["ann_date"] > wide["trade_date"]).sum())
    missing = wide.isna().mean() * 100

    print("=== 宽表自检 ===")
    print(f"总行数: {nn}")
    print(f"股票数: {n_code}")
    print(f"交易日范围: {wide['trade_date'].min()} ~ {wide['trade_date'].max()}")
    print(f"(code, trade_date) 重复行: {dup}")
    print(f"剔除负复权价样本: {neg_before}")
    print(f"有效建模样本（label 非空）: {n_valid}")
    print(f"无未来函数违规（ann_date > trade_date）: {leak}")
    print("缺失率(%):")
    print(missing.round(2).to_string())
    print("\n标签分布（label: 1涨 / 0震荡 / -1跌）:")
    print(wide["label"].value_counts(dropna=False).sort_index().to_string())
    print(f"\n输出：{WIDE_CSV}")


if __name__ == "__main__":
    main()