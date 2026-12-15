# -*- coding: utf-8 -*-
"""
第二阶段（2/2）：区间标注 + 模板匹配，生成模式识别库 patterns.json。

流程：
  - 读 kline 前复权价，裁剪到实验区间，剔除负复权价异常样本
  - 对每只股票做 ZigZag 标注（阈值 5%），提取相邻枢轴点之间的「价格片段」
  - 每个片段做 min-max 归一化 + 线性插值到固定长度（消除了幅度，只保留形状）
  - 全部片段池做 KMeans 聚类，簇数在 [k_min, k_max] 内用轮廓系数（silhouette）选取
  - 相似度度量 = 欧氏距离（片段等长归一后可直接算）

输出 patterns.json 结构（可 json.load 加载复用）：
    version / params / n_segments / n_clusters / silhouette / cluster_centers /
    cluster_sizes / segments[]
  第三阶段据此对每个样本窗口（归一化 + 等长）与各簇中心算欧氏距离，生成相似度特征。

用法：
  python build_patterns.py
"""
import json
import os

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

KL_CSV = os.path.join(BASE_DIR, CFG["output"]["kline"])
OUT_JSON = os.path.join(BASE_DIR, CFG["output"]["patterns"])

START = pd.Timestamp(CFG["stage2"]["start"])
END = pd.Timestamp(CFG["stage2"]["end"])
ZPCT = CFG["stage2"]["zigzag"]["threshold"]
K_MIN = CFG["stage2"]["patterns"]["k_min"]
K_MAX = CFG["stage2"]["patterns"]["k_max"]
SEG_LEN = CFG["stage2"]["patterns"]["segment_len"]
METRIC = CFG["stage2"]["patterns"]["metric"]
RS = CFG["stage2"]["patterns"]["random_state"]


def zigzag_pivots(prices, pct):
    """经典 ZigZag：返回枢轴点 [(idx, price, kind)]，kind:+1 顶点 / -1 谷点 / 0 起点。"""
    n = len(prices)
    if n < 2:
        return []
    pivots = [(0, prices[0], 0)]
    trend = 0  # 0 未定, +1 上涨, -1 下跌
    ext_idx, ext_price = 0, prices[0]
    for i in range(1, n):
        p = prices[i]
        if trend == 0:
            if p >= prices[0] * (1 + pct):
                trend, ext_idx, ext_price = 1, i, p
            elif p <= prices[0] * (1 - pct):
                trend, ext_idx, ext_price = -1, i, p
            continue
        if trend == 1:
            if p > ext_price:
                ext_idx, ext_price = i, p
            elif p <= ext_price * (1 - pct):  # 自高点回撤超阈值 -> 确认顶点
                pivots.append((ext_idx, ext_price, 1))
                trend, ext_idx, ext_price = -1, i, p
        else:  # trend == -1
            if p < ext_price:
                ext_idx, ext_price = i, p
            elif p >= ext_price * (1 + pct):  # 自低点反弹超阈值 -> 确认谷点
                pivots.append((ext_idx, ext_price, -1))
                trend, ext_idx, ext_price = 1, i, p
    if trend != 0:
        pivots.append((ext_idx, ext_price, 1 if trend == 1 else -1))
    return pivots


def extract_segments(df, pct):
    """单只股票：ZigZag 后提取归一化等长片段，返回 (向量列表, 元信息列表)。"""
    g = df.sort_values("date")
    prices = g["close"].to_numpy()
    dates = g["date"].dt.strftime("%Y-%m-%d").to_numpy()
    pivots = zigzag_pivots(prices, pct)

    vecs, metas = [], []
    for k in range(len(pivots) - 1):
        i0, _, _ = pivots[k]
        i1, _, _ = pivots[k + 1]
        seg = prices[i0:i1 + 1]
        if len(seg) < 2:
            continue
        lo, hi = seg.min(), seg.max()
        if hi - lo < 1e-12:  # 平段无形状，跳过
            continue
        norm = (seg - lo) / (hi - lo)
        x = np.linspace(0, 1, len(norm))
        xq = np.linspace(0, 1, SEG_LEN)
        vecs.append(np.interp(xq, x, norm))
        metas.append((dates[i0], dates[i1]))
    return vecs, metas


def main():
    kl = pd.read_csv(KL_CSV, dtype={"code": str})
    kl["date"] = pd.to_datetime(kl["date"])
    kl = kl[(kl["date"] >= START) & (kl["date"] <= END)].copy()
    kl = kl[~((kl["adj_factor"] <= 0) | (kl["raw_close"] <= 0))].copy()

    vectors, seg_meta = [], []
    for code, df in kl.groupby("code"):
        vecs, metas = extract_segments(df, ZPCT)
        for v, (d0, d1) in zip(vecs, metas):
            vectors.append(v)
            seg_meta.append({"code": code, "start": d0, "end": d1})

    X = np.asarray(vectors, dtype=float)
    n_seg = len(X)
    print(f"提取价格片段 {n_seg} 个，长度归一化到 {SEG_LEN}")

    # 簇数搜索（轮廓系数）
    sill = {}
    best_k, best_score = None, -1.0
    for k in range(K_MIN, max(K_MIN, K_MAX) + 1):
        if k >= n_seg or n_seg < 2:
            continue
        try:
            km = KMeans(n_clusters=k, random_state=RS, n_init=10).fit(X)
            lab = km.labels_
            if len(np.unique(lab)) < 2:
                continue
            sc = silhouette_score(X, lab)
        except Exception as e:
            print(f"  k={k} 跳过: {e}")
            continue
        sill[k] = round(float(sc), 4)
        print(f"  k={k}: silhouette={sill[k]:.4f}")
        if sc > best_score:
            best_score, best_k = sc, k

    if best_k is None:  # 片段过少时的兜底
        best_k = min(max(K_MIN, 2), max(n_seg - 1, 2))
        print(f"  轮廓系数不可用，兜底取 k={best_k}")

    km_final = KMeans(n_clusters=best_k, random_state=RS, n_init=10).fit(X)
    labels = km_final.labels_.tolist()

    for m, lab in zip(seg_meta, labels):
        m["cluster"] = int(lab)

    result = {
        "version": "stage2-patterns-1.0",
        "params": {
            "start": str(START.date()),
            "end": str(END.date()),
            "zigzag_threshold": ZPCT,
            "segment_len": SEG_LEN,
            "metric": METRIC,
            "random_state": RS,
        },
        "n_segments": n_seg,
        "n_clusters": int(best_k),
        "silhouette": sill,
        "cluster_centers": km_final.cluster_centers_.tolist(),
        "cluster_sizes": [int((np.asarray(labels) == c).sum()) for c in range(best_k)],
        "segments": seg_meta,
        "note": ("相似度度量=欧氏距离；片段已 min-max 归一化并插值到等长。" 
                 "第三阶段对每样本价格窗口做同样归一化等长后，与各簇中心计算欧氏距离得到相似度特征。"),
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n=== 模式库自检 ===")
    print(f"簇数 K: {best_k}")
    print(f"各簇样本数: {result['cluster_sizes']}")
    print(f"片段总数: {n_seg}")
    per_code = pd.Series([m["code"] for m in seg_meta]).value_counts()
    print(f"覆盖股票数: {per_code.size}")
    print(f"输出：{OUT_JSON}")


if __name__ == "__main__":
    main()