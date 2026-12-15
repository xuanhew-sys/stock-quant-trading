# -*- coding: utf-8 -*-
"""
从日线数据（day/day/*.csv）计算人气代理指标，输出一张长表 sentiment.csv。

指标（全部只用当日及之前的历史数据，无未来函数）：
    turnover_rate  换手率 = 当日成交量 / 流通股本 * 100（%）
    amount_pct     成交额分位 = 当日成交额在过去 roll 个交易日的百分位（0~1）
    volume_ratio   量比 = 当日成交量 / 过去 5 个交易日的日均成交量

工程规范：
  - 纯本地计算，无需缓存；默认股票池读 config.yaml 的 paths.pool（stock_pool.csv）。
  - 断点续传 progress/sentiment.json：记录已完成 code，重跑时跳过、输出续写（不重复）。
  - 可复现：day 目录 / 股本表 / 回看窗口均读 config.yaml。

用法：
    python build_sentiment.py                       # 处理股票池（stock_pool.csv）全部股票
    python build_sentiment.py --codes-file codes.txt # 只处理指定代码
    python build_sentiment.py --limit 10             # 只处理前 10 只，快速测试
"""
import argparse
import json
import os

import pandas as pd
import yaml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

DAY_DIR = os.path.join(BASE_DIR, CFG["paths"]["day_dir"])
CAPITAL_XLSX = os.path.join(BASE_DIR, CFG["paths"]["capital"])
OUT_CSV = os.path.join(BASE_DIR, CFG["output"]["sentiment"])
PROGRESS_PATH = os.path.join(BASE_DIR, CFG["progress_dir"], "sentiment.json")


def read_capital(xlsx_path):
    """读取 StockID.xlsx，返回 {6位代码: 流通股本} 映射。"""
    sid = pd.read_excel(xlsx_path)
    sid["code6"] = sid["代码"].astype(str).str[-6:]
    return dict(zip(sid["code6"], sid["流通股本"]))


def read_codes(path):
    """读取股票代码清单文件（csv/txt/xls/xlsx），自动识别代码列并补零到 6 位。"""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xls", ".xlsx"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, header=None, engine="python")
    cols = list(df.columns)
    col = None
    for c in cols:  # 优先匹配成分股/证券/股票代码列
        s = str(c)
        if any(k in s for k in ("成份券代码", "成分券代码", "证券代码", "股票代码",
                                "Constituent", "Security Code", "Stock Code")):
            col = c
            break
    if col is None:  # 次选含“代码”但不含“指数”
        col = next(
            (c for c in cols if ("代码" in str(c) or "Code" in str(c))
             and "指数" not in str(c) and "Index" not in str(c)),
            cols[0],
        )
    return (
        df[col].astype(str)
        .str.extract(r"(\d+)")[0]
        .str.zfill(6)
        .dropna()
        .unique()
        .tolist()
    )


def load_pool_codes():
    """读 config 指定的股票池，返回 6 位代码列表。"""
    pool = pd.read_csv(os.path.join(BASE_DIR, CFG["paths"]["pool"]), dtype={"code": str})
    return pool["code"].str.zfill(6).tolist()


def _load_progress():
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, encoding="utf-8") as f:
            return json.load(f).get("done", [])
    return []


def _save_progress(done):
    os.makedirs(os.path.dirname(PROGRESS_PATH), exist_ok=True)
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump({"done": sorted(set(done))}, f, ensure_ascii=False, indent=2)


def process_one(code, capital, day_dir, roll):
    """计算单只股票的人气指标，返回精简后的 DataFrame。"""
    fp = os.path.join(day_dir, code + ".csv")
    df = pd.read_csv(
        fp,
        names=["date", "open", "high", "low", "close", "vol", "amount"],
        encoding="gbk",
    )
    df = df.iloc[:-1]  # 删除末行“数据来源:通达信”
    for col in ["vol", "amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["vol", "amount"]).copy()

    df["trade_date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("trade_date")

    df["turnover_rate"] = df["vol"] / capital * 100
    # 成交额在过去 roll 日的百分位（仅用历史，窗口右对齐）
    df["amount_pct"] = df["amount"].rolling(roll, min_periods=1).rank(pct=True)
    # 量比：当日量 / 过去 5 日均量（shift 排除当日）
    df["volume_ratio"] = df["vol"] / df["vol"].rolling(5, min_periods=1).mean().shift(1)

    out = df[["trade_date", "turnover_rate", "amount_pct", "volume_ratio"]].copy()
    out["code"] = code
    return out[["code", "trade_date", "turnover_rate", "amount_pct", "volume_ratio"]]


def main():
    parser = argparse.ArgumentParser(description="计算换手率/成交额分位等人气代理指标")
    parser.add_argument("--day-dir", default=DAY_DIR)
    parser.add_argument("--capital", default=CAPITAL_XLSX)
    parser.add_argument("--out", default=OUT_CSV)
    parser.add_argument("--codes-file", default=None, help="可选：只处理该文件中的股票代码")
    parser.add_argument("--roll", type=int, default=CFG["sentiment"]["roll"],
                        help="成交额分位回看窗口（交易日）")
    parser.add_argument("--limit", type=int, default=0, help="可选：只处理前 N 只（测试用）")
    args = parser.parse_args()

    capital = read_capital(args.capital)

    if args.codes_file:
        codes = read_codes(args.codes_file)
    else:
        codes = sorted(load_pool_codes())   # 按代码升序，输出确定性排序
    if args.limit > 0:
        codes = codes[: args.limit]

    done = set(_load_progress())
    if not os.path.exists(args.out):
        # 输出文件缺失：进度不可信，视作全新开始（覆盖输出）
        done = set()
    todo = [c for c in codes if c not in done]
    if not todo:
        print(f"所有 {len(codes)} 只均已完成，无需重跑（断点续传命中）。")
        return

    print(f"共 {len(codes)} 只，已完成 {len(done)} 只，待处理 {len(todo)} 只")

    skipped = []
    written = 0
    first = len(done) == 0
    for i, code in enumerate(todo, 1):
        fp = os.path.join(args.day_dir, code + ".csv")
        cap = capital.get(code)
        if not os.path.exists(fp):
            continue
        if cap is None or pd.isna(cap) or cap <= 0:
            skipped.append(code)  # 无流通股本（多为退市股），无法算换手率
            continue
        out = process_one(code, cap, args.day_dir, args.roll)
        if out.empty:
            continue
        out.to_csv(args.out, mode="a" if not first else "w", header=first, index=False)
        first = False
        written += 1
        done.add(code)
        _save_progress(done)
        if i % 200 == 0:
            print(f"已处理 {i}/{len(todo)}")

    print(f"完成：本次处理 {written} 只，跳过 {len(skipped)} 只（无流通股本），"
          f"累计完成 {len(done)} 只。")
    print(f"输出：{args.out}")
    if skipped and len(skipped) <= 20:
        print(f"跳过代码：{skipped}")


if __name__ == "__main__":
    main()