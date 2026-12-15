# -*- coding: utf-8 -*-
"""
第三阶段（1/2）：建模与评估。

流程：
  - 读 wide.csv + patterns.json
  - 构造特征：相似度特征（样本价格窗口 -> 各簇中心欧氏距离）
              + 价格原始/派生 + 人气 + 财务
  - 按时间先后切分（70/15/15，切分点按日期确定，不随机打乱）
  - 基线 = 全预测多数类（震荡）
  - LightGBM 三分类 + 类别权重（balanced -> sample_weight），Optuna 在验证集上最大化 macro-F1
  - 测试集评估（accuracy / macro-F1 / 混淆矩阵 / 分类报告），与基线对比
  - 保存模型 lgb_model.txt 与报告 model_report.json

用法：
  python train_model.py
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import yaml
import lightgbm as lgb
import optuna
import optuna.logging
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

WIDE_CSV = os.path.join(BASE_DIR, CFG["output"]["wide"])
PAT_JSON = os.path.join(BASE_DIR, CFG["output"]["patterns"])
MODEL_FILE = os.path.join(BASE_DIR, CFG["stage3"]["model_file"])
REPORT_FILE = os.path.join(BASE_DIR, CFG["stage3"]["report_file"])

SPLIT = CFG["stage3"]["split"]
SIM_WINDOW = CFG["stage3"]["sim_window"]
N_TRIALS = CFG["stage3"]["optuna"]["n_trials"]
SEED = CFG["stage3"]["optuna"]["seed"]

# 原始标签 -1/0/1 -> LightGBM 类别号 0/1/2（须连续）：0=跌, 1=震荡, 2=涨
LABEL_MAP = {-1: 0, 0: 1, 1: 2}

RAW_PRICE_COLS = ["open", "high", "low", "close", "raw_close", "adj_factor", "vol", "amount"]
DERIV_COLS = ["ret_1d", "ret_5d", "ret_20d", "volatility_20d"]
SENT_COLS = ["turnover_rate", "amount_pct", "volume_ratio"]
FIN_COLS = ["roe", "revenue_yoy", "profit_yoy", "debt_ratio", "gross_margin", "eps"]


def load_patterns(path):
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    return np.asarray(p["cluster_centers"], dtype=float)


def build_sim_features(wide, centers):
    """相似度特征：每个样本 -> 到各簇中心的欧氏距离。

    wide 需按 code, trade_date 升序且 index 为 0..n-1。
    取截至当日 SIM_WINDOW 个有效收盘价（跳过停牌 NaN），min-max 归一化后
    与各簇中心算欧氏距离；窗口不足或为平段（无形状）时记 NaN。
    """
    n_clusters = centers.shape[0]
    sim = np.full((len(wide), n_clusters), np.nan, dtype=float)
    for code, g in wide.groupby("code", sort=False):
        idx = g.index.to_numpy()
        prices = g["close"].to_numpy()
        for k, row_pos in enumerate(idx):
            win = []
            j = k
            while j >= 0 and len(win) < SIM_WINDOW:
                p = prices[j]
                if not np.isnan(p):
                    win.append(p)
                j -= 1
            if len(win) < SIM_WINDOW:
                continue
            w = np.asarray(win[::-1], dtype=float)
            lo, hi = w.min(), w.max()
            if hi - lo < 1e-12:
                continue
            vec = (w - lo) / (hi - lo)
            sim[row_pos, :] = np.linalg.norm(centers - vec[None, :], axis=1)
    return sim


def add_price_derived(wide):
    """派生价格特征（按股票分组，只用当日及之前信息，无未来函数）。"""
    g = wide.groupby("code", sort=False)["close"]
    wide["ret_1d"] = wide["close"] / g.shift(1) - 1
    wide["ret_5d"] = wide["close"] / g.shift(5) - 1
    wide["ret_20d"] = wide["close"] / g.shift(20) - 1
    wide["volatility_20d"] = wide.groupby("code", sort=False)["close"].transform(
        lambda s: s.pct_change().rolling(20).std()
    )
    return wide


def build_features(wide, centers):
    """构造全部特征，返回 (df, feature_cols)。"""
    wide = wide.sort_values(["code", "trade_date"]).reset_index(drop=True)
    sim = build_sim_features(wide, centers)
    for c in range(centers.shape[0]):
        wide[f"sim_{c}"] = sim[:, c]
    wide = add_price_derived(wide)
    feat_cols = (
        [f"sim_{c}" for c in range(centers.shape[0])]
        + RAW_PRICE_COLS + DERIV_COLS + SENT_COLS + FIN_COLS
    )
    return wide, feat_cols


def time_split(df, split=SPLIT):
    """按时间先后切分，切分点按日期确定（同一日期不跨边界）。"""
    df = df.sort_values("trade_date").reset_index(drop=True)
    n = len(df)
    d1 = df["trade_date"].iloc[int(n * split[0])]
    d2 = df["trade_date"].iloc[int(n * (split[0] + split[1]))]
    train = df[df["trade_date"] <= d1]
    val = df[(df["trade_date"] > d1) & (df["trade_date"] <= d2)]
    test = df[df["trade_date"] > d2]
    return train, val, test


def objective(trial, X_train, y_train, sw_train, X_val, y_val):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "random_state": SEED,
        "n_jobs": -1,
        "verbosity": -1,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train, sample_weight=sw_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    pred = model.predict(X_val)
    return f1_score(y_val, pred, average="macro")


def main():
    warnings.filterwarnings("ignore")
    wide = pd.read_csv(WIDE_CSV, dtype={"code": str})
    wide["trade_date"] = pd.to_datetime(wide["trade_date"])
    centers = load_patterns(PAT_JSON)
    n_clusters = centers.shape[0]

    wide, feat_cols = build_features(wide, centers)

    # 仅用 label 非空的有效样本
    df_model = wide[wide["label"].notna()].copy()
    train, val, test = time_split(df_model)

    X_train = train[feat_cols]
    y_train = train["label"].map(LABEL_MAP).astype(int).to_numpy()
    X_val = val[feat_cols]
    y_val = val["label"].map(LABEL_MAP).astype(int).to_numpy()
    X_test = test[feat_cols]
    y_test = test["label"].map(LABEL_MAP).astype(int).to_numpy()

    # 类别权重（balanced）-> sample_weight
    classes = np.unique(y_train)
    cw = compute_class_weight("balanced", classes=classes, y=y_train)
    sw_train = cw[y_train]

    # 基线 = 全预测多数类（震荡）
    majority = int(pd.Series(y_train).mode()[0])
    y_base = np.full_like(y_test, majority)
    base_acc = accuracy_score(y_test, y_base)
    base_f1 = f1_score(y_test, y_base, average="macro", zero_division=0)

    print("=== 数据切分 ===")
    print(f"有效样本: {len(df_model)}  特征数: {len(feat_cols)}  簇数: {n_clusters}")
    print(f"训练: {len(train)}  验证: {len(val)}  测试: {len(test)}")
    print(f"切分日期边界: 训练<= {train['trade_date'].max().date()} / "
          f"验证 {val['trade_date'].min().date()}~{val['trade_date'].max().date()} / "
          f"测试>= {test['trade_date'].min().date()}")
    print("训练集标签分布(mapped 0跌/1震荡/2涨):",
          pd.Series(y_train).value_counts().sort_index().to_dict())
    print(f"基线(全预测多数类 {majority})：accuracy={base_acc:.4f}  macro-F1={base_f1:.4f}")

    # Optuna 调优
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, sw_train, X_val, y_val),
        n_trials=N_TRIALS,
        show_progress_bar=False,
    )
    best_params = study.best_params
    print(f"\n最优超参: {best_params}")
    print(f"最优验证集 macro-F1: {study.best_value:.4f}")

    # 最终模型（最优超参 + early_stopping）
    final_model = lgb.LGBMClassifier(**best_params)
    final_model.fit(
        X_train, y_train, sample_weight=sw_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    # 测试集评估
    y_pred_test = final_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test, average="macro")
    cm = confusion_matrix(y_test, y_pred_test).tolist()
    cls_report = classification_report(
        y_test, y_pred_test,
        target_names=["跌", "震荡", "涨"], zero_division=0, output_dict=True,
    )

    passed = test_f1 > base_f1

    print("\n=== 测试集评估 ===")
    print(f"accuracy: {test_acc:.4f}   macro-F1: {test_f1:.4f}")
    print(f"基线 macro-F1: {base_f1:.4f}  ->  {'达标' if passed else '未达标'}")
    print("混淆矩阵(行=真实, 列=预测, 顺序 跌/震荡/涨):")
    print(np.asarray(cm))
    print(classification_report(y_test, y_pred_test,
                                target_names=["跌", "震荡", "涨"], zero_division=0))

    # 保存模型与报告
    with open(MODEL_FILE, "w", encoding="utf-8") as f:
        f.write(final_model.booster_.model_to_string())
    report = {
        "feature_cols": feat_cols,
        "label_map": LABEL_MAP,
        "n_clusters": n_clusters,
        "split": {
            "ratio": SPLIT,
            "train_end": str(train["trade_date"].max().date()),
            "valid_end": str(val["trade_date"].max().date()),
        },
        "n_samples": {
            "train": int(len(train)),
            "valid": int(len(val)),
            "test": int(len(test)),
        },
        "baseline": {
            "majority_class": majority,
            "accuracy": float(base_acc),
            "macro_f1": float(base_f1),
        },
        "best_params": best_params,
        "best_valid_macro_f1": float(study.best_value),
        "test_metrics": {
            "accuracy": float(test_acc),
            "macro_f1": float(test_f1),
            "confusion_matrix": cm,
            "classification_report": cls_report,
        },
        "passed": bool(passed),
        "note": "本结果为课程实验中间结果，不构成投资建议。",
    }
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n模型已保存: {MODEL_FILE}")
    print(f"报告已保存: {REPORT_FILE}")


if __name__ == "__main__":
    main()
