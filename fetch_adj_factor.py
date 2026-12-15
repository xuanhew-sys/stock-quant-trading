# -*- coding: utf-8 -*-
"""
任务2：为本地日线补齐「原始收盘价」与「复权因子」。

口径（已确认）：
    本地 day/day/{code}.csv 的 close 为通达信「前复权价」；本脚本用 akshare 新浪源拉
    「未复权」日线，按 (code, date) 对齐后计算：
        adj_factor = 前复权 close / 未复权 close
    自然满足 前复权价 = 原始价 * adj_factor，与前复权价严格自洽。
    注：仅中国神华 601088 存在 14 个交易日（2020 年）前复权价为负，adj_factor 为负，
        属前复权口径本身缺陷，如实保留并在第二阶段预处理时统一处理。

输出 kline.csv（长表）：
    code, date, open, high, low, close, volume, amount, raw_close, adj_factor
    其中 open/high/low/close 为前复权价（沿用本地），raw_close 为未复权收盘价。

用法：
    python fetch_adj_factor.py --limit 1          # 先跑 1 只验证
    python fetch_adj_factor.py                    # 跑全部 30 只
"""
import time
import argparse

import akshare as ak
import pandas as pd

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DAY_DIR = os.path.join(BASE_DIR, "day", "day")
POOL_CSV = os.path.join(BASE_DIR, "stock_pool.csv")
OUT_CSV = os.path.join(BASE_DIR, "kline.csv")
START = "20180101"
END = "20261231"  # 覆盖本地 day 最新交易日（约 2026-11-20）


def _symbol(code):
    """6 位代码转新浪带市场前缀的 symbol（6 开头沪市，其余深市）。"""
    return ("sh" if code[0] == "6" else "sz") + code


def read_day(code):
    """读取本地 day 前复权价，返回以 YYYY-MM-DD 为索引的 DataFrame。"""
    df = pd.read_csv(
        os.path.join(DAY_DIR, f"{code}.csv"),
        names=["date", "open", "high", "low", "close", "vol", "amount"],
        encoding="gbk",
    )
    df = df.iloc[:-1]  # 删除末行“数据来源:通达信”
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"]).copy()
    for col in ["open", "high", "low", "close", "vol", "amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["close"]).copy()
    df = df[df["date"] >= "2018-01-01"]
    return df.set_index("date")


def fetch_raw(code):
    """用 akshare 新浪源拉未复权日线，返回以 date 为索引、含 raw_close 的 DataFrame。"""
    raw = ak.stock_zh_a_hist_sina(
        symbol=_symbol(code), start_date=START, end_date=END, adjust=""
    )
    raw = raw.rename(columns={"close": "raw_close"})
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw[["date", "raw_close"]].copy()
    raw["raw_close"] = pd.to_numeric(raw["raw_close"], errors="coerce")
    raw = raw.dropna(subset=["raw_close"])
    return raw.set_index("date")


def process_one(code):
    """对齐前复权与未复权，计算 adj_factor，返回合并后的 DataFrame 与统计。"""
    day = read_day(code)
    raw = fetch_raw(code)

    m = day.join(raw, how="inner")
    if m.empty:
        return None, {"code": code, "note": "对齐后为空（日期无交集）"}

    m = m[m["raw_close"] > 0].copy()
    m["adj_factor"] = m["close"] / m["raw_close"]

    out = m.reset_index().rename(columns={"index": "date"})
    out = out[
        ["date", "open", "high", "low", "close", "vol", "amount", "raw_close", "adj_factor"]
    ]
    out["code"] = code
    out = out[
        ["code", "date", "open", "high", "low", "close", "vol", "amount", "raw_close", "adj_factor"]
    ]

    neg = int((out["adj_factor"] <= 0).sum())
    stats = {
        "code": code,
        "note": "ok",
        "rows": len(out),
        "adj_min": out["adj_factor"].min(),
        "adj_max": out["adj_factor"].max(),
        "adj_last": out["adj_factor"].iloc[-1],
        "adj_neg_rows": neg,
    }
    return out, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 只（测试用）")
    parser.add_argument("--sleep", type=float, default=0.8, help="每只股票间休眠秒数，避免限频")
    args = parser.parse_args()

    pool = pd.read_csv(POOL_CSV, dtype={"code": str})
    codes = pool["code"].str.zfill(6).tolist()
    if args.limit > 0:
        codes = codes[: args.limit]

    first = True
    summary = []
    for i, code in enumerate(codes, 1):
        try:
            out, stats = process_one(code)
        except Exception as e:  # 网络/接口异常单独记录，不中断后续
            print(f"[{i}/{len(codes)}] {code} 失败: {e}")
            summary.append({"code": code, "note": f"失败: {e}"})
            time.sleep(args.sleep)
            continue

        if out is not None:
            out.to_csv(OUT_CSV, mode="a" if not first else "w", header=first, index=False)
            first = False
        summary.append(stats)
        print(f"[{i}/{len(codes)}] {code}: rows={stats.get('rows')} "
              f"adj_last={stats.get('adj_last'):.4f} neg={stats.get('adj_neg_rows')}")
        time.sleep(args.sleep)

    sdf = pd.DataFrame(summary)
    print("\n=== 汇总 ===")
    print(sdf.to_string(index=False))
    if not first:
        print(f"\n输出：{OUT_CSV}")


if __name__ == "__main__":
    main()