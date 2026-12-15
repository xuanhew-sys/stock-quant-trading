# -*- coding: utf-8 -*-
"""从沪深300成分股按行业分层随机选取30只作为股票池，结果可复现（固定随机种子）。"""
import os

import numpy as np
import pandas as pd

SEED = 42
N_POOL = 30
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONS = os.path.join(ROOT, "data", "raw", "000300cons.xls")
STOCKID = os.path.join(ROOT, "data", "raw", "StockID.xlsx")
OUT = os.path.join(ROOT, "data", "raw", "stock_pool.csv")
DAY_DIR = os.path.join(ROOT, "data", "raw", "day")


def _list_date(code):
    """用本地日线最早交易日近似上市日；文件缺失返回 NaT。"""
    f = os.path.join(DAY_DIR, f"{code}.csv")
    if not os.path.exists(f):
        return pd.NaT
    df = pd.read_csv(f, encoding="gbk", header=None, nrows=5)
    d = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    d = d[d.notna()]
    return d.iloc[0] if len(d) else pd.NaT


def main():
    # 1.沪深300成分股代码
    cons = pd.read_excel(CONS)
    col = next((c for c in cons.columns if "成份券代码" in str(c)), cons.columns[0])
    codes = cons[col].astype(str).str.extract(r"(\d+)")[0].str.zfill(6).tolist()

    # 2.全市场快照（行业/市值/股本）
    st = pd.read_excel(STOCKID)
    st.columns = st.columns.str.strip()
    st["code"] = st["代码"].astype(str).str.extract(r"(\d+)")[0].str.zfill(6)

    pool = st[st["code"].isin(codes)].copy()
    pool = pool[~pool["名称"].astype(str).str.contains(r"ST|退", na=False)]
    pool = pool[pool["总市值"].notna()].copy()

    # 2.1 剔除上市不足1年的股票（相对2025-12-31）
    pool["list_date"] = pool["code"].apply(_list_date)
    excluded = pool[pool["list_date"] > pd.Timestamp("2024-12-31")]
    if len(excluded):
        print("剔除上市不足1年:")
        print(excluded[["code", "名称", "list_date"]].to_string(index=False))
    pool = pool[pool["list_date"] <= pd.Timestamp("2024-12-31")].copy()

    # 3.按“所属行业”最大余数法分配名额
    sizes = pool.groupby("所属行业").size()
    quota = (sizes / sizes.sum() * N_POOL).astype(float)
    quota = quota[quota > 0]
    base = np.floor(quota).astype(int)
    remain = N_POOL - int(base.sum())
    frac = quota - base
    for h in frac.sort_values(ascending=False).index[:remain]:
        base[h] += 1

    # 4.每行业内随机抽（固定种子保证可复现）
    picked = []
    for h, n in base.items():
        if n <= 0:
            continue
        sub = pool[pool["所属行业"] == h]
        picked.append(sub.sample(int(n), random_state=SEED))
    result = pd.concat(picked).drop_duplicates(subset="code")

    result = result.sort_values("总市值", ascending=False)
    result = result[["code", "名称", "所属行业", "细分行业", "总市值", "流通市值", "总股本", "流通股本"]]
    result.to_csv(OUT, index=False, encoding="utf-8-sig")

    print(f"股票池 {len(result)} 只，覆盖 {result['所属行业'].nunique()} 个行业")
    print("行业分布：")
    print(result["所属行业"].value_counts().to_string())
    print("保存至", OUT)


if __name__ == "__main__":
    main()