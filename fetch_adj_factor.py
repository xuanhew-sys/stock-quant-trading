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

工程规范：
    - 缓存 cache/kline/sina_{symbol}_{start}_{end}.pkl：新浪未复权日线原始响应，命中即不请求。
    - 断点续传 progress/adj_factor.json：记录已完成 code，重跑时跳过（失败不标记，下次重试）。
    - 可复现：所有路径 / 日期 / sleep 均读 config.yaml。

输出 kline.csv（长表）：
    code, date, open, high, low, close, vol, amount, raw_close, adj_factor
    其中 open/high/low/close 为前复权价（沿用本地），raw_close 为未复权收盘价。

用法：
    python fetch_adj_factor.py --limit 1          # 先跑 1 只验证
    python fetch_adj_factor.py                    # 跑全部 30 只（断点续传）
"""
import argparse
import json
import os
import time

import akshare as ak
import pandas as pd
import yaml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

DAY_DIR = os.path.join(BASE_DIR, CFG["paths"]["day_dir"])
POOL_CSV = os.path.join(BASE_DIR, CFG["paths"]["pool"])
OUT_CSV = os.path.join(BASE_DIR, CFG["output"]["kline"])
CACHE_DIR = os.path.join(BASE_DIR, CFG["cache_dir"], "kline")
PROGRESS_PATH = os.path.join(BASE_DIR, CFG["progress_dir"], "adj_factor.json")
START = CFG["kline"]["start"]
END = CFG["kline"]["end"]


def _symbol(code):
    """6 位代码转新浪带市场前缀的 symbol（6 开头沪市，其余深市）。"""
    return ("sh" if code[0] == "6" else "sz") + code


def _cache_path(key):
    return os.path.join(CACHE_DIR, f"{key}.pkl")


def _cache_get(key):
    p = _cache_path(key)
    return pd.read_pickle(p) if os.path.exists(p) else None


def _cache_set(key, df):
    os.makedirs(CACHE_DIR, exist_ok=True)
    df.to_pickle(_cache_path(key))


def _load_progress():
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, encoding="utf-8") as f:
            return json.load(f).get("done", [])
    return []


def _save_progress(done):
    os.makedirs(os.path.dirname(PROGRESS_PATH), exist_ok=True)
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump({"done": sorted(set(done))}, f, ensure_ascii=False, indent=2)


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
    """用 akshare 新浪源拉未复权日线（带缓存），返回以 date 为索引、含 raw_close 的 DataFrame。"""
    key = f"sina_{_symbol(code)}_{START}_{END}"
    raw = _cache_get(key)
    if raw is None:
        raw = ak.stock_zh_a_hist_sina(
            symbol=_symbol(code), start_date=START, end_date=END, adjust=""
        )
        raw = raw.rename(columns={"close": "raw_close"})
        raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
        raw = raw[["date", "raw_close"]].copy()
        raw["raw_close"] = pd.to_numeric(raw["raw_close"], errors="coerce")
        raw = raw.dropna(subset=["raw_close"]).sort_values("date").reset_index(drop=True)
        _cache_set(key, raw)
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
    parser.add_argument("--sleep", type=float, default=CFG["kline"]["sleep"],
                        help="每只股票间休眠秒数，避免限频")
    args = parser.parse_args()

    pool = pd.read_csv(POOL_CSV, dtype={"code": str})
    codes = pool["code"].str.zfill(6).tolist()
    if args.limit > 0:
        codes = codes[: args.limit]

    done = set(_load_progress())
    if not os.path.exists(OUT_CSV):
        # 输出文件缺失：进度不可信，视作全新开始（覆盖输出）
        done = set()
    todo = [c for c in codes if c not in done]
    if not todo:
        print(f"所有 {len(codes)} 只均已完成，无需重跑（断点续传命中）。")
        return

    print(f"共 {len(codes)} 只，已完成 {len(done)} 只，待处理 {len(todo)} 只")

    first = len(done) == 0
    summary = []
    for i, code in enumerate(todo, 1):
        try:
            out, stats = process_one(code)
        except Exception as e:  # 网络/接口异常单独记录，不中断后续，下次重跑会重试
            print(f"[{i}/{len(todo)}] {code} 失败: {e}")
            summary.append({"code": code, "note": f"失败: {e}"})
            time.sleep(args.sleep)
            continue

        if out is not None:
            out.to_csv(OUT_CSV, mode="a" if not first else "w", header=first, index=False)
            first = False
            done.add(code)
            _save_progress(done)
        summary.append(stats)
        print(f"[{i}/{len(todo)}] {code}: rows={stats.get('rows')} "
              f"adj_last={stats.get('adj_last'):.4f} neg={stats.get('adj_neg_rows')}")
        time.sleep(args.sleep)

    sdf = pd.DataFrame(summary)
    print("\n=== 汇总 ===")
    print(sdf.to_string(index=False))
    print(f"\n输出：{OUT_CSV}（累计完成 {len(done)} 只）")


if __name__ == "__main__":
    main()