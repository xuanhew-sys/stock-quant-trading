# -*- coding: utf-8 -*-
"""
第三阶段（1/2）：特征工程，生成 data/processed/features.csv。

职责：
  - 读 wide.csv + patterns.json（9 模板）
  - 相似度特征：样本价格窗口（最近 SIM_WINDOW 个有效交易日收盘价）-> 线性插值到
    模板长度 + z-score -> 与 9 模板欧氏距离 -> 按类(涨/跌/震荡)取最小值 -> 3 维
  - 派生价格特征（ret_1d/5d/20d、volatility_20d，只用当日及之前，无未来函数）
  - 组特征：价格原始 + 派生 + 人气 + 财务

输出 data/processed/features.csv 字段：code, trade_date, label + 全部特征列。

用法：
  python src/build_features.py
"""
import json
import os

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

WIDE_CSV = os.path.join(ROOT, CFG["output"]["wide"])
PAT_JSON = os.path.join(ROOT, CFG["output"]["patterns"])
FEAT_CSV = os.path.join(ROOT, CFG["output"]["features"])

SIM_WINDOW = CFG["stage3"]["sim_window"]

# 原始标签 -1/0/1 -> LightGBM 类别号 0/1/2（须连续）：0=跌, 1=震荡, 2=涨
LABEL_MAP = {-1: 0, 0: 1, 1: 2}

RAW_PRICE_COLS = ["open", "high", "low", "close", "raw_close", "adj_factor", "vol", "amount"]
DERIV_COLS = ["ret_1d", "ret_5d", "ret_20d", "volatility_20d"]
SENT_COLS = ["turnover_rate", "amount_pct", "volume_ratio"]
FIN_COLS = ["roe", "revenue_yoy", "profit_yoy", "debt_ratio", "gross_margin", "eps"]

SIM_COLS = ["sim_up", "sim_down", "sim_flat"]  # 与上涨/下跌/震荡模板的按类最小距离
FEAT_COLS = SIM_COLS + RAW_PRICE_COLS + DERIV_COLS + SENT_COLS + FIN_COLS

# 特征中文解释（用于特征重要性与预测的主要依据）
FEATURE_DESC = {
    "sim_up": "与上涨模板最小距离（越小越像上涨形态）",
    "sim_down": "与下跌模板最小距离（越小越像下跌形态）",
    "sim_flat": "与震荡模板最小距离（越小越像震荡形态）",
    "open": "开盘价", "high": "最高价", "low": "最低价", "close": "收盘价",
    "raw_close": "未复权收盘价", "adj_factor": "复权因子",
    "vol": "成交量", "amount": "成交额",
    "ret_1d": "1日收益率", "ret_5d": "5日收益率", "ret_20d": "20日收益率",
    "volatility_20d": "20日波动率",
    "turnover_rate": "换手率", "amount_pct": "成交额分位", "volume_ratio": "量比",
    "roe": "净资产收益率", "revenue_yoy": "营收同比", "profit_yoy": "净利同比",
    "debt_ratio": "资产负债率", "gross_margin": "销售毛利率", "eps": "每股收益",
}


def load_patterns(path):
    """返回 (centers, template_categories)：centers 形状 (9, 20)，categories 长度 9。"""
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    templates = p["templates"]
    centers = np.asarray([t["center"] for t in templates], dtype=float)
    categories = [t["category"] for t in templates]
    return centers, categories


def build_sim_features(wide, centers, template_categories):
    """3 维相似度特征：每样本价格窗口 -> 9 模板欧氏距离 -> 按类取最小值。

    wide 需按 code, trade_date 升序且 index 为 0..n-1。
    取截至当日 SIM_WINDOW 个有效收盘价（跳过停牌 NaN），线性插值到模板长度后
    z-score 标准化，与各模板算欧氏距离，按类(涨/跌/震荡)取最小值。
    窗口不足或为常量段时记 NaN。
    """
    seg_len = centers.shape[1]
    cats = ["up", "down", "flat"]
    cat_of_template = np.array([cats.index(c) for c in template_categories])
    sim = np.full((len(wide), len(cats)), np.nan, dtype=float)

    for code, g in wide.groupby("code", sort=False):
        idx = g.index.to_numpy()
        prices = g["close"].to_numpy()
        for k, row_pos in enumerate(idx):
            win = []
            j = k
            while j >= 0 and len(win) < SIM_WINDOW:
                p = prices[j]
                if not np.isnan(p):
                    win.append(p)
                j -= 1
            if len(win) < SIM_WINDOW:
                continue
            w = np.asarray(win[::-1], dtype=float)
            x = np.linspace(0, 1, len(w))
            xq = np.linspace(0, 1, seg_len)
            vec = np.interp(xq, x, w)
            sd = vec.std()
            if sd < 1e-12:
                continue
            vec = (vec - vec.mean()) / sd
            dists = np.linalg.norm(centers - vec[None, :], axis=1)  # (9,)
            for c in range(len(cats)):
                sim[row_pos, c] = dists[cat_of_template == c].min()
    return sim


def add_price_derived(wide):
    """派生价格特征（按股票分组，只用当日及之前信息，无未来函数）。"""
    g = wide.groupby("code", sort=False)["close"]
    wide["ret_1d"] = wide["close"] / g.shift(1) - 1
    wide["ret_5d"] = wide["close"] / g.shift(5) - 1
    wide["ret_20d"] = wide["close"] / g.shift(20) - 1
    wide["volatility_20d"] = wide.groupby("code", sort=False)["close"].transform(
        lambda s: s.pct_change().rolling(20).std()
    )
    return wide


def build_features(wide, centers, template_categories):
    """构造全部特征，返回 (df, feature_cols)。"""
    wide = wide.sort_values(["code", "trade_date"]).reset_index(drop=True)
    sim = build_sim_features(wide, centers, template_categories)
    wide["sim_up"] = sim[:, 0]
    wide["sim_down"] = sim[:, 1]
    wide["sim_flat"] = sim[:, 2]
    wide = add_price_derived(wide)
    return wide, FEAT_COLS


def main():
    wide = pd.read_csv(WIDE_CSV, dtype={"code": str})
    wide["trade_date"] = pd.to_datetime(wide["trade_date"])
    centers, template_categories = load_patterns(PAT_JSON)

    wide, feat_cols = build_features(wide, centers, template_categories)
    out = wide[["code", "trade_date", "label"] + feat_cols]
    out.to_csv(FEAT_CSV, index=False)

    n_valid = int(out["label"].notna().sum())
    print("=== 特征工程自检 ===")
    print(f"总行数: {len(out)}   特征列数: {len(feat_cols)}   有效样本(label 非空): {n_valid}")
    print("特征缺失率(%):")
    print(out[feat_cols].isna().mean().mul(100).round(2).to_string())
    print(f"\n输出：{FEAT_CSV}")


if __name__ == "__main__":
    main()
