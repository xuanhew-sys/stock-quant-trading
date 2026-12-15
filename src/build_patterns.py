# -*- coding: utf-8 -*-
"""
第二阶段（2/2）：区间标注 + 模板匹配，生成模式识别库 patterns.json。

按任务书附录 C 实现「9 模板方案」：
  - 读 kline 前复权价，裁剪到实验区间，剔除负复权价异常样本
  - ZigZag（阈值 5%）切段，并把每段归为 涨 / 跌 / 震荡 三类：
      · 段内累计涨幅为正 -> 上涨段；为负 -> 下跌段
      · 段内振幅始终未超阈值但持续天数 >= min_flat_days -> 震荡段
  - 每段取收盘价序列，线性插值重采样到 segment_len 点，再 z-score 标准化
    （z-score 去掉量纲与位置偏移，只保留形状；与任务书附录 C 一致，非 min-max）
  - 同类形态内 KMeans K=3，簇心即模板 -> 3 类 x 3 簇 = 9 个模板
  - 相似度度量 = 欧氏距离（模板与查询窗口均已 z-score + 等长）

输出 patterns.json（可 json.load 复用）：
    version / params / n_segments / n_categories /
    templates[]（9 个，含 category / k / center / size） / template_categories /
    category_sizes / segments[]
  第三阶段据此对每样本窗口做同样 z-score + 等长，与 9 个模板算欧氏距离，
  按类取最小值得到 3 维相似度特征（与上涨/下跌/震荡模板距离）。

用法：
  python build_patterns.py
"""
import json
import os

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

KL_CSV = os.path.join(ROOT, CFG["output"]["kline"])
OUT_JSON = os.path.join(ROOT, CFG["output"]["patterns"])

START = pd.Timestamp(CFG["stage2"]["start"])
END = pd.Timestamp(CFG["stage2"]["end"])
ZPCT = CFG["stage2"]["zigzag"]["threshold"]
K_PER_CAT = CFG["stage2"]["patterns"]["k_per_category"]
MIN_FLAT = CFG["stage2"]["patterns"]["min_flat_days"]
SEG_LEN = CFG["stage2"]["patterns"]["segment_len"]
METRIC = CFG["stage2"]["patterns"]["metric"]
RS = CFG["stage2"]["patterns"]["random_state"]

CAT_ORDER = ["up", "down", "flat"]  # 涨 / 跌 / 震荡
CAT_CN = {"up": "上涨", "down": "下跌", "flat": "震荡"}


def segment_series(prices, pct, min_flat):
    """把单只股票价格序列切分为 涨/跌/震荡 三类片段，返回 [(i0, i1, kind)]。

    kind: 'up'（上涨）/'down'（下跌）/'flat'（震荡）
    - 震荡段：段内振幅始终未超阈值且持续天数 >= min_flat；
    - 上涨/下跌段：ZigZag 确认的转折点之间区间，按段内累计涨幅正负归类。
    仅用历史价格，无未来信息。
    """
    n = len(prices)
    segs = []
    if n < 2:
        return segs

    i = 0
    while i < n - 1:
        # 1) 先探测从 i 起的震荡段：振幅始终 <= pct 且持续 >= min_flat
        lo = hi = prices[i]
        j = i + 1
        while j < n:
            if prices[j] < lo:
                lo = prices[j]
            if prices[j] > hi:
                hi = prices[j]
            if hi / lo - 1 > pct:
                break
            j += 1
        if j - i >= min_flat:
            segs.append((i, j - 1, "flat"))
            i = j  # 从越界日继续，避免与后续趋势段重叠
            continue

        # 2) 否则走 ZigZag，识别一段趋势（顶点/谷点确认需反向变动超阈值）
        trend = 0
        ext_idx, ext_price = i, prices[i]
        k = i + 1
        while k < n:
            p = prices[k]
            if trend == 0:
                if p >= prices[i] * (1 + pct):
                    trend, ext_idx, ext_price = 1, k, p
                elif p <= prices[i] * (1 - pct):
                    trend, ext_idx, ext_price = -1, k, p
                k += 1
                continue
            if trend == 1:
                if p > ext_price:
                    ext_idx, ext_price = k, p
                elif p <= ext_price * (1 - pct):  # 自高点回撤超阈值 -> 确认顶点
                    break
            else:
                if p < ext_price:
                    ext_idx, ext_price = k, p
                elif p >= ext_price * (1 + pct):  # 自低点反弹超阈值 -> 确认谷点
                    break
            k += 1

        seg_end = ext_idx if trend != 0 else n - 1
        if seg_end <= i:
            seg_end = n - 1
        cum = prices[seg_end] / prices[i] - 1
        kind = "up" if cum > 0 else ("down" if cum < 0 else "flat")
        segs.append((i, seg_end, kind))
        i = seg_end
    return segs


def to_shape(seg_close):
    """收盘价序列 -> 线性插值到 SEG_LEN 点 + z-score 标准化。常量段返回 None。"""
    x = np.linspace(0, 1, len(seg_close))
    xq = np.linspace(0, 1, SEG_LEN)
    y = np.interp(xq, x, seg_close)
    sd = y.std()
    if sd < 1e-12:
        return None
    return (y - y.mean()) / sd


def main():
    kl = pd.read_csv(KL_CSV, dtype={"code": str})
    kl["date"] = pd.to_datetime(kl["date"])
    kl = kl[(kl["date"] >= START) & (kl["date"] <= END)].copy()
    kl = kl[~((kl["adj_factor"] <= 0) | (kl["raw_close"] <= 0))].copy()

    vectors, metas = [], []
    for code, df in kl.groupby("code"):
        g = df.sort_values("date")
        prices = g["close"].to_numpy()
        dates = g["date"].dt.strftime("%Y-%m-%d").to_numpy()
        for i0, i1, kind in segment_series(prices, ZPCT, MIN_FLAT):
            seg = prices[i0:i1 + 1]
            if len(seg) < 2:
                continue
            vec = to_shape(seg)
            if vec is None:
                continue
            vectors.append(vec)
            metas.append({"code": code, "start": dates[i0], "end": dates[i1],
                          "category": kind})

    n_seg = len(vectors)
    print(f"提取价格片段 {n_seg} 个，插值到 {SEG_LEN} 点并 z-score 标准化")
    cat_counts = pd.Series([m["category"] for m in metas]).value_counts()
    print("片段分类分布:", {CAT_CN[k]: int(v) for k, v in cat_counts.items()})

    # 按类聚类：同类内 KMeans K=3 -> 簇心即模板
    templates, template_categories = [], []
    for cat in CAT_ORDER:
        idxs = [t for t, m in enumerate(metas) if m["category"] == cat]
        X = np.asarray([vectors[t] for t in idxs], dtype=float)
        n_cat = len(X)
        if n_cat == 0:
            print(f"[警告] 类别 {CAT_CN[cat]} 无片段，跳过")
            continue
        k = min(K_PER_CAT, n_cat)  # 兜底：片段不足 3 时取实际数
        km = KMeans(n_clusters=k, random_state=RS, n_init=10).fit(X)
        labels = km.labels_
        for t, lab in zip(idxs, labels):
            metas[t]["template"] = int(lab)
        for c in range(k):
            templates.append({
                "category": cat,
                "k": c,
                "center": km.cluster_centers_[c].tolist(),
                "size": int((labels == c).sum()),
            })
            template_categories.append(cat)
        print(f"  {CAT_CN[cat]}: 片段 {n_cat} 个 -> {k} 个模板，"
              f"各簇样本数 {[int((labels == c).sum()) for c in range(k)]}")

    result = {
        "version": "stage2-patterns-2.0",
        "params": {
            "start": str(START.date()),
            "end": str(END.date()),
            "zigzag_threshold": ZPCT,
            "min_flat_days": MIN_FLAT,
            "segment_len": SEG_LEN,
            "normalization": "z-score",
            "k_per_category": K_PER_CAT,
            "metric": METRIC,
            "random_state": RS,
        },
        "n_segments": n_seg,
        "n_categories": len(CAT_ORDER),
        "templates": templates,
        "template_categories": template_categories,
        "category_sizes": {cat: int(cat_counts.get(cat, 0)) for cat in CAT_ORDER},
        "segments": metas,
        "note": ("相似度度量=欧氏距离；模板与查询窗口均线性插值到等长并做 z-score 标准化"
                 "（去量纲与位置，只保留形状）。第三阶段对每样本价格窗口做同样处理后，"
                 "与 9 个模板算欧氏距离，按类取最小值得到 3 维相似度特征。"),
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n=== 模式库自检 ===")
    print(f"模板总数: {len(templates)}（应为 9 = 3 类 x 3 簇）")
    print(f"各模板: " + ", ".join(
        f"{CAT_CN[t['category']]}{t['k']}(n={t['size']})" for t in templates))
    per_code = pd.Series([m["code"] for m in metas]).value_counts()
    print(f"片段总数: {n_seg}   覆盖股票数: {per_code.size}")
    print(f"输出：{OUT_JSON}")


if __name__ == "__main__":
    main()
