# -*- coding: utf-8 -*-
"""
生成 output/checks/data_checks.txt：可核对的行数 / 主键唯一 / 缺失率 / 无未来函数 / 分布。

用法：
  python src/make_checks.py
"""
import json
import os

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

KL = os.path.join(ROOT, CFG["output"]["kline"])
FIN = os.path.join(ROOT, CFG["output"]["finance"])
SENT = os.path.join(ROOT, CFG["output"]["sentiment"])
WIDE = os.path.join(ROOT, CFG["output"]["wide"])
PAT = os.path.join(ROOT, CFG["output"]["patterns"])
FEAT = os.path.join(ROOT, CFG["output"]["features"])
OUT = os.path.join(ROOT, "output", "checks", "data_checks.txt")


def _missing(df):
    return df.isna().mean().mul(100).round(2)


def check_table(name, path, key, date_col=None, parse_dates=None):
    df = pd.read_csv(path, dtype={"code": str})
    lines = [f"### {name}：{os.path.basename(path)}"]
    lines.append(f"  行数: {len(df)}")
    if date_col and date_col in df.columns:
        lines.append(f"  {date_col} 范围: {df[date_col].min()} ~ {df[date_col].max()}")
    dup = int(df.duplicated(subset=key).sum())
    lines.append(f"  主键 {key} 重复行: {dup}")
    lines.append("  缺失率(%):")
    lines.append(_missing(df).to_string())
    lines.append("")
    return df, lines


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = ["# 数据校验结果（可核对）", f"# 生成时间戳略；数据根目录 {ROOT}", ""]

    # 三张原始表
    for name, path, key, dcol in [
        ("原始表 K线", KL, ["code", "date"], "date"),
        ("原始表 财务", FIN, ["code", "end_date"], "end_date"),
        ("原始表 人气", SENT, ["code", "trade_date"], "trade_date"),
    ]:
        _, lines = check_table(name, path, key, dcol)
        out += lines

    # 宽表
    wide, lines = check_table("宽表（含标签）", WIDE, ["code", "trade_date"], "trade_date")
    leak = int((wide["ann_date"] > wide["trade_date"]).sum())
    lines = lines[:-1]  # 去掉末尾空行
    lines.append(f"  无未来函数违规（ann_date > trade_date）: {leak}")
    lines.append(f"  有效建模样本（label 非空）: {int(wide['label'].notna().sum())}")
    lines.append("  标签分布(1涨/0震荡/-1跌):")
    lines.append(wide["label"].value_counts(dropna=False).sort_index().to_string())
    lines.append("")
    out += lines

    # 模式库
    with open(PAT, encoding="utf-8") as f:
        pat = json.load(f)
    out += ["### 模式库 patterns.json"]
    out += [f"  模板数: {len(pat['templates'])}（应为 9 = 3 类 x 3 簇）"]
    out += [f"  片段数: {pat['n_segments']}   分类分布: {pat['category_sizes']}"]
    out += [f"  标准化方式: {pat['params'].get('normalization')}   "
            f"每类簇数: {pat['params'].get('k_per_category')}"]
    out += [""]

    # 特征表
    feat, lines = check_table("特征表", FEAT, ["code", "trade_date"], "trade_date")
    lines = lines[:-1]
    lines.append(f"  特征列数: {len([c for c in feat.columns if c not in ('code','trade_date','label')])}")
    lines.append(f"  有效样本（label 非空）: {int(feat['label'].notna().sum())}")
    lines.append("")
    out += lines

    text = "\n".join(out)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\n已生成 {OUT}")


if __name__ == "__main__":
    main()
