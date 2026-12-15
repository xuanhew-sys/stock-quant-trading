# -*- coding: utf-8 -*-
"""
生成 output/figures 下的三张图：
  - template_comparison.png   9 模板与代表性原始走势对照（附录 A「模板对照图」）
  - confusion_matrix.png      测试集混淆矩阵
  - feature_importance.png    特征重要性 top10（gain）

用法：
  python src/make_figures.py
"""
import json
import os

import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

PAT_JSON = os.path.join(ROOT, CFG["output"]["patterns"])
KL_CSV = os.path.join(ROOT, CFG["output"]["kline"])
REPORT_FILE = os.path.join(ROOT, CFG["stage3"]["report_file"])
FIG_DIR = os.path.join(ROOT, "output", "figures")

SEG_LEN = CFG["stage2"]["patterns"]["segment_len"]
START = pd.Timestamp(CFG["stage2"]["start"])
END = pd.Timestamp(CFG["stage2"]["end"])

CAT_CN = {"up": "上涨", "down": "下跌", "flat": "震荡"}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def to_shape(close):
    """收盘价序列 -> 插值到 SEG_LEN 点 + z-score。"""
    close = np.asarray(close, dtype=float)
    if len(close) < 2:
        return None
    x = np.linspace(0, 1, len(close))
    xq = np.linspace(0, 1, SEG_LEN)
    y = np.interp(xq, x, close)
    sd = y.std()
    if sd < 1e-12:
        return None
    return (y - y.mean()) / sd


def make_template_comparison():
    with open(PAT_JSON, encoding="utf-8") as f:
        pat = json.load(f)
    templates = pat["templates"]
    segments = pat["segments"]

    kl = pd.read_csv(KL_CSV, dtype={"code": str})
    kl["date"] = pd.to_datetime(kl["date"])
    kl = kl[(kl["date"] >= START) & (kl["date"] <= END)]
    kl["date"] = kl["date"].dt.strftime("%Y-%m-%d")
    by_code = {c: g for c, g in kl.groupby("code")}

    def seg_vec(code, start, end):
        g = by_code.get(code)
        if g is None:
            return None
        sub = g[(g["date"] >= start) & (g["date"] <= end)]["close"].to_numpy()
        return to_shape(sub)

    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    xq = np.arange(SEG_LEN)
    for i, cat in enumerate(["up", "down", "flat"]):
        for j in range(3):
            ax = axes[i][j]
            tpl = next(t for t in templates if t["category"] == cat and t["k"] == j)
            center = np.asarray(tpl["center"])
            # 选取离簇心最近的 2 个代表性片段（原始走势）
            reps = [s for s in segments if s["category"] == cat and s.get("template") == j]
            best = []
            for s in reps:
                v = seg_vec(s["code"], s["start"], s["end"])
                if v is None:
                    continue
                d = float(np.linalg.norm(v - center))
                best.append((d, v))
            best.sort(key=lambda t: t[0])
            for _, v in best[:2]:
                ax.plot(xq, v, color="0.7", lw=0.8, alpha=0.9)
            ax.plot(xq, center, color="#d62728", lw=2.2, label="模板中心")
            ax.set_title(f"{CAT_CN[cat]}模板{j}（n={tpl['size']}）", fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0 and j == 0:
                ax.legend(loc="best", fontsize=8)
    fig.suptitle("9 个价格形态模板与代表性原始走势对照（z-score 标准化，20 点）", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(FIG_DIR, "template_comparison.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"已生成 {out}")


def make_confusion_matrix():
    with open(REPORT_FILE, encoding="utf-8") as f:
        rep = json.load(f)
    cm = np.asarray(rep["test_metrics"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["跌", "震荡", "涨"]
    ax.set_xticks(range(3)); ax.set_xticklabels(labels)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels)
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    for r in range(3):
        for c in range(3):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                    color="white" if cm[r, c] > cm.max() / 2 else "black")
    ax.set_title("测试集混淆矩阵")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "confusion_matrix.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"已生成 {out}")


def make_feature_importance():
    with open(REPORT_FILE, encoding="utf-8") as f:
        rep = json.load(f)
    imp = rep["feature_importance_top10"]
    names = list(imp.keys())[::-1]
    vals = [imp[k] for k in names]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(names, vals, color="#1f77b4")
    ax.set_xlabel("importance (gain)")
    ax.set_title("特征重要性 top10（gain）")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "feature_importance.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"已生成 {out}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    make_template_comparison()
    make_confusion_matrix()
    make_feature_importance()


if __name__ == "__main__":
    main()
