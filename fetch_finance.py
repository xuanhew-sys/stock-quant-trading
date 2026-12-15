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
  使用会造成未来函数，故弃用；ann_date 一律取自资产负债表 F10 的 NOTICE_DATE（逐期正确，
  覆盖 2018 起的全部季报与年报）。

输出 finance.csv（长表）：
    code, ann_date, end_date, roe, revenue_yoy, profit_yoy, debt_ratio, gross_margin, eps
    主键 (code, ann_date, end_date)

用法：
    python fetch_finance.py --limit-periods 2 --limit-stocks 2   # 快速验证
    python fetch_finance.py                                       # 全量
"""
import argparse
import os
import time

import akshare as ak
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POOL_CSV = os.path.join(BASE_DIR, "stock_pool.csv")
OUT_CSV = os.path.join(BASE_DIR, "finance.csv")

# 报告期：2018Q1 ~ 2025Q4 + 最新已披露的 2026Q1~Q3
PERIODS = [f"{y}{q}" for y in range(2018, 2026) for q in ("0331", "0630", "0930", "1231")]
PERIODS += ["20260331", "20260630", "20260930"]

IND_COL_MAP = {
    "每股收益": "eps",
    "净资产收益率": "roe",
    "营业总收入-同比增长": "revenue_yoy",
    "净利润-同比增长": "profit_yoy",
    "销售毛利率": "gross_margin",
}
IND_COLS = ["code", "end_date", "eps", "roe", "revenue_yoy", "profit_yoy", "gross_margin"]
BAL_COLS = ["code", "end_date", "ann_date", "debt_ratio"]


def _symbol(code):
    """6 位代码转东财市场前缀（6 开头沪市 SH，其余深市 SZ）。"""
    return ("SH" if code[0] == "6" else "SZ") + code


def load_pool():
    pool = pd.read_csv(POOL_CSV, dtype={"code": str})
    codes = pool["code"].str.zfill(6).tolist()
    return set(codes), codes


def fetch_indicators(periods, codes_set, sleep):
    """业绩报表：按报告期遍历，返回指标长表 (code, end_date, 指标...)。"""
    frames = []
    for i, p in enumerate(periods, 1):
        df = ak.stock_yjbb_em(date=p)
        df["code"] = df["股票代码"].astype(str).str.zfill(6)
        df = df[df["code"].isin(codes_set)].copy()
        df["end_date"] = f"{p[:4]}-{p[4:6]}-{p[6:]}"
        df = df.rename(columns=IND_COL_MAP)
        frames.append(df[IND_COLS])
        print(f"  业绩报表 {i}/{len(periods)} 期 {p}: 命中 {len(df)} 只")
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
    """单只股票资产负债表 F10，带重试。返回债务率长表 (可能为空)。"""
    sym = _symbol(code)
    last = None
    for attempt in range(1, retries + 1):
        try:
            return _balance_to_long(ak.stock_balance_sheet_by_report_em(symbol=sym), code)
        except Exception as e:
            last = e
            print(f"    {code} 负债表第 {attempt} 次失败: {e}")
            time.sleep(2 * attempt)
    return pd.DataFrame(columns=BAL_COLS)


def fetch_balance(codes, limit_stocks, sleep):
    """资产负债表 F10（按报告期）：全历史季报+年报，返回债务率长表。"""
    frames = []
    for i, code in enumerate(codes, 1):
        one = fetch_balance_one(code)
        frames.append(one)
        print(f"  负债表 {i}/{len(codes)} {code}: {len(one)} 期")
        if limit_stocks and i >= limit_stocks:
            break
        time.sleep(sleep)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="采集财务数据")
    parser.add_argument("--limit-periods", type=int, default=0, help="只采最近 N 个报告期（测试用）")
    parser.add_argument("--limit-stocks", type=int, default=0, help="负债表只处理前 N 只（测试用）")
    parser.add_argument("--sleep", type=float, default=0.5, help="接口间休眠秒数，避免限频")
    args = parser.parse_args()

    codes_set, codes = load_pool()
    periods = PERIODS[-args.limit_periods:] if args.limit_periods else PERIODS

    print(f"股票池 {len(codes)} 只，报告期 {len(periods)} 个（{periods[0]} ~ {periods[-1]}）")
    print("[1/2] 采集业绩指标（业绩报表）...")
    ind = fetch_indicators(periods, codes_set, args.sleep)

    print("[2/2] 采集债务率+公告日（资产负债表 F10）...")
    bal = fetch_balance(codes, args.limit_stocks, args.sleep)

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