# -*- coding: utf-8 -*-
"""
任务3：采集财务数据，输出 finance.csv 长表。

方案（已确认，规范从简）：
  - 指标值（roe/revenue_yoy/profit_yoy/gross_margin/eps）：东财「业绩报表」stock_yjbb_em，
    按报告期遍历 20180331 ~ 20260930（最新已披露季报）。数值已逐期核实正确。
  - 债务率 debt_ratio + 公告日 ann_date：东财 F10 资产负债表接口
    stock_balance_sheet_by_report_em（NOTICE_DATE 逐期正确，覆盖 2018 起全部季报+年报）。
    debt_ratio = TOTAL_LIABILITIES / TOTAL_ASSETS * 100
  - 对齐：按 (code, end_date) 合并；end_date 取 REPORT_DATE 日期部分，统一 YYYY-MM-DD。

口径说明（重要）：
  业绩报表的「最新公告日期」是公司“最新”公告日（≠该报告期自己的公告日），若当 ann_date
  使用会造成未来函数，故弃用；ann_date 一律取自资产负债表 F10 的 NOTICE_DATE（逐期正确）。

工程规范：
  - 缓存 cache/finance/{yjbb_报告期, balance_SYMBOL}.pkl：接口原始响应，命中即不请求。
  - 断点续传 progress/finance.json：记录已完成报告期与股票；财务输出是 (code,end_date) 的
    全量 merge，故采用「全部遍历 + 缓存优先」模型：已完成项从缓存重放（不请求），未完成
    项才请求接口，输出始终完整，可安全中断续跑。
  - 可复现：报告期 / 字段映射 / sleep 均读 config.yaml。

输出 finance.csv（长表）：
    code, ann_date, end_date, roe, revenue_yoy, profit_yoy, debt_ratio, gross_margin, eps
    主键 (code, ann_date, end_date)

用法：
    python fetch_finance.py --limit-periods 2 --limit-stocks 2   # 快速验证
    python fetch_finance.py                                       # 全量（缓存优先，断点续传）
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

POOL_CSV = os.path.join(BASE_DIR, CFG["paths"]["pool"])
OUT_CSV = os.path.join(BASE_DIR, CFG["output"]["finance"])
CACHE_DIR = os.path.join(BASE_DIR, CFG["cache_dir"], "finance")
PROGRESS_PATH = os.path.join(BASE_DIR, CFG["progress_dir"], "finance.json")

IND_COL_MAP = CFG["finance"]["ind_col_map"]
IND_COLS = ["code", "end_date", "eps", "roe", "revenue_yoy", "profit_yoy", "gross_margin"]
BAL_COLS = ["code", "end_date", "ann_date", "debt_ratio"]


def _symbol(code):
    """6 位代码转东财市场前缀（6 开头沪市 SH，其余深市 SZ）。"""
    return ("SH" if code[0] == "6" else "SZ") + code


def _periods():
    """由 config 生成全部报告期：start_year~end_year 的四个季度 + 最新已披露额外期。"""
    fy = CFG["finance"]["start_year"]
    ty = CFG["finance"]["end_year"]
    periods = [f"{y}{q}" for y in range(fy, ty + 1)
               for q in ("0331", "0630", "0930", "1231")]
    return periods + list(CFG["finance"]["extra_periods"])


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
            d = json.load(f)
    else:
        d = {}
    return set(d.get("yjbb_periods", [])), set(d.get("balance_codes", []))


def _save_progress(yjbb_periods, balance_codes):
    os.makedirs(os.path.dirname(PROGRESS_PATH), exist_ok=True)
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "yjbb_periods": sorted(set(yjbb_periods)),
            "balance_codes": sorted(set(balance_codes)),
        }, f, ensure_ascii=False, indent=2)


def load_pool():
    pool = pd.read_csv(POOL_CSV, dtype={"code": str})
    codes = pool["code"].str.zfill(6).tolist()
    return set(codes), codes


def fetch_indicators(periods, codes_set, sleep, done_periods, done_codes):
    """业绩报表：全部遍历 + 缓存优先，返回指标长表 (code, end_date, 指标...)。"""
    frames = []
    for i, p in enumerate(periods, 1):
        key = f"yjbb_{p}"
        df = _cache_get(key)
        if df is None:
            df = ak.stock_yjbb_em(date=p)
            _cache_set(key, df)
            tag = "拉取"
        else:
            tag = "缓存命中"
        df = df.copy()
        df["code"] = df["股票代码"].astype(str).str.zfill(6)
        df = df[df["code"].isin(codes_set)].copy()
        df["end_date"] = f"{p[:4]}-{p[4:6]}-{p[6:]}"
        df = df.rename(columns=IND_COL_MAP)
        frames.append(df[IND_COLS])
        done_periods.add(p)
        _save_progress(done_periods, done_codes)
        print(f"  业绩报表 {i}/{len(periods)} 期 {p}: {tag}，命中 {len(df)} 只")
        time.sleep(sleep)
    return pd.concat(frames, ignore_index=True)


def _balance_to_long(df, code):
    """资产负债表 F10 输出 -> 债务率长表 (code, end_date, ann_date, debt_ratio)。"""
    if df is None or df.empty:
        return pd.DataFrame(columns=BAL_COLS)
    out = pd.DataFrame({
        "code": code,
        "end_date": pd.to_datetime(df["REPORT_DATE"], errors="coerce").dt.strftime("%Y-%m-%d"),
        "ann_date": pd.to_datetime(df["NOTICE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d"),
        "debt_ratio": pd.to_numeric(df["TOTAL_LIABILITIES"], errors="coerce")
                      / pd.to_numeric(df["TOTAL_ASSETS"], errors="coerce") * 100,
    })
    out = out.dropna(subset=["end_date"])
    return out[["code", "end_date", "ann_date", "debt_ratio"]]


def fetch_balance_one(code, retries=3):
    """单只股票资产负债表 F10（缓存优先 + 重试）。返回 (债务率长表, 是否成功)。"""
    sym = _symbol(code)
    key = f"balance_{sym}"
    cached = _cache_get(key)
    if cached is not None:
        return _balance_to_long(cached, code), True
    last = None
    for attempt in range(1, retries + 1):
        try:
            raw = ak.stock_balance_sheet_by_report_em(symbol=sym)
            _cache_set(key, raw)
            return _balance_to_long(raw, code), True
        except Exception as e:
            last = e
            print(f"    {code} 负债表第 {attempt} 次失败: {e}")
            time.sleep(2 * attempt)
    return pd.DataFrame(columns=BAL_COLS), False


def fetch_balance(codes, limit_stocks, sleep, done_codes, done_periods):
    """资产负债表 F10：全部遍历 + 缓存优先，返回债务率长表。"""
    frames = []
    for i, code in enumerate(codes, 1):
        one, ok = fetch_balance_one(code)
        frames.append(one)
        if ok:
            done_codes.add(code)
            _save_progress(done_periods, done_codes)
            print(f"  负债表 {i}/{len(codes)} {code}: {len(one)} 期")
        else:
            print(f"  负债表 {i}/{len(codes)} {code}: 采集失败，下次重跑重试")
        if limit_stocks and i >= limit_stocks:
            break
        time.sleep(sleep)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="采集财务数据")
    parser.add_argument("--limit-periods", type=int, default=0, help="只采最近 N 个报告期（测试用）")
    parser.add_argument("--limit-stocks", type=int, default=0, help="负债表只处理前 N 只（测试用）")
    parser.add_argument("--sleep", type=float, default=CFG["finance"]["sleep"],
                        help="接口间休眠秒数，避免限频")
    args = parser.parse_args()

    codes_set, codes = load_pool()
    periods = _periods()
    if args.limit_periods:
        periods = periods[-args.limit_periods:]

    done_periods, done_codes = _load_progress()

    print(f"股票池 {len(codes)} 只，报告期 {len(periods)} 个（{periods[0]} ~ {periods[-1]}）")
    print("[1/2] 采集业绩指标（业绩报表）...")
    ind = fetch_indicators(periods, codes_set, args.sleep, done_periods, done_codes)

    print("[2/2] 采集债务率+公告日（资产负债表 F10）...")
    bal = fetch_balance(codes, args.limit_stocks, args.sleep, done_codes, done_periods)

    merged = ind.merge(bal, on=["code", "end_date"], how="left")
    merged = merged[
        ["code", "ann_date", "end_date", "roe", "revenue_yoy",
         "profit_yoy", "debt_ratio", "gross_margin", "eps"]
    ].sort_values(["code", "end_date"], kind="stable")
    merged.to_csv(OUT_CSV, index=False)

    # ---- 自检汇总 ----
    n = len(merged)
    missing = merged.isna().mean() * 100
    print("\n=== 自检 ===")
    print(f"总行数: {n}")
    print(f"股票数: {merged['code'].nunique()}")
    print(f"end_date 范围: {merged['end_date'].min()} ~ {merged['end_date'].max()}")
    dup = merged.duplicated(subset=["code", "end_date"]).sum()
    print(f"(code, end_date) 重复行: {dup}")
    print("缺失率(%):")
    print(missing.round(2).to_string())
    print(f"\n输出：{OUT_CSV}")

    # 抽查茅台，便于人工核对
    mt = merged[merged["code"] == "600519"].head(8)
    if not mt.empty:
        print("\n== 茅台 600519 抽查 ==")
        print(mt.to_string(index=False))


if __name__ == "__main__":
    main()