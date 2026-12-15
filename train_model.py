# -*- coding: utf-8 -*-
"""
第三阶段（1/2）：建模与评估。

流程：
  - 读 wide.csv + patterns.json（9 模板）
  - 构造特征：相似度特征（样本价格窗口 -> 9 模板欧氏距离，按类取最小值 -> 3 维）
              + 价格原始/派生 + 人气 + 财务
  - 按时间先后切分（70/15/15，切分点按日期确定，不随机打乱）
  - 基线 = 全预测多数类（震荡）
  - LightGBM 三分类 + 类别权重（balanced -> sample_weight），Optuna 在验证集上最大化 macro-F1
  - 测试集评估（accuracy / macro-F1 / 混淆矩阵 / 分类报告），与基线对比
  - 对照实验：去掉 3 维相似度特征、相同超参重训，比较 macro-F1 变化（说明模式库是否提供信息）
  - 特征重要性：输出 top10（gain）并解释关键特征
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

SIM_COLS = ["sim_up", "sim_down", "sim_flat"]  # 与上涨/下跌/震荡模板的按类最小距离

# 特征中文解释（用于特征重要性与预测的主要依据）
FEATURE_DESC = {
    "sim_up": "与上涨模板最小距离（越小越像上涨形态）",
    "sim_down": "与下跌模板最小距离（越小越像下跌形态）",
    "sim_flat": "与震荡模板最小距离（越小越像震荡形态）",
    "open": "开盘价", "high": "最高价", "low": "最低价", "close": "收盘价",
    "raw_close": "未复权收盘价", "adj_factor": "复权因子",
    "vol": "成交量", "amount": "成交额",
    "ret_1d": "1日收益率", "ret_5d": "5日收益率", "ret_20d": "20日收益率",
    "volatility_20d": "20日波动率",
    "turnover_rate": "换手率", "amount_pct": "成交额分位", "volume_ratio": "量比",
    "roe": "净资产收益率", "revenue_yoy": "营收同比", "profit_yoy": "净利同比",
    "debt_ratio": "资产负债率", "gross_margin": "销售毛利率", "eps": "每股收益",
}


def load_patterns(path):
    """返回 (centers, template_categories)：centers 形状 (9, 20)，categories 长度 9。"""
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    templates = p["templates"]
    centers = np.asarray([t["center"] for t in templates], dtype=float)
    categories = [t["category"] for t in templates]
    return centers, categories


def build_sim_features(wide, centers, template_categories):
    """3 维相似度特征：每样本价格窗口 -> 9 模板欧氏距离 -> 按类取最小值。

    wide 需按 code, trade_date 升序且 index 为 0..n-1。
    取截至当日 SIM_WINDOW 个有效收盘价（跳过停牌 NaN），线性插值到模板长度后
    z-score 标准化，与各模板算欧氏距离，按类(涨/跌/震荡)取最小值。
    窗口不足或为常量段时记 NaN。
    """
    seg_len = centers.shape[1]
    cats = ["up", "down", "flat"]
    cat_of_template = np.array([cats.index(c) for c in template_categories])
    sim = np.full((len(wide), len(cats)), np.nan, dtype=float)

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
            x = np.linspace(0, 1, len(w))
            xq = np.linspace(0, 1, seg_len)
            vec = np.interp(xq, x, w)
            sd = vec.std()
            if sd < 1e-12:
                continue
            vec = (vec - vec.mean()) / sd
            dists = np.linalg.norm(centers - vec[None, :], axis=1)  # (9,)
            for c in range(len(cats)):
                sim[row_pos, c] = dists[cat_of_template == c].min()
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


def build_features(wide, centers, template_categories):
    """构造全部特征，返回 (df, feature_cols)。"""
    wide = wide.sort_values(["code", "trade_date"]).reset_index(drop=True)
    sim = build_sim_features(wide, centers, template_categories)
    wide["sim_up"] = sim[:, 0]
    wide["sim_down"] = sim[:, 1]
    wide["sim_flat"] = sim[:, 2]
    wide = add_price_derived(wide)
    feat_cols = SIM_COLS + RAW_PRICE_COLS + DERIV_COLS + SENT_COLS + FIN_COLS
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


def fit_and_eval(X_train, y_train, sw_train, X_val, y_val, X_test, y_test, params):
    """用给定超参训练（early stopping）并返回测试集指标与模型。"""
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train, sample_weight=sw_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    y_pred = model.predict(X_test)
    return model, {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
    }


def main():
    warnings.filterwarnings("ignore")
    wide = pd.read_csv(WIDE_CSV, dtype={"code": str})
    wide["trade_date"] = pd.to_datetime(wide["trade_date"])
    centers, template_categories = load_patterns(PAT_JSON)

    wide, feat_cols = build_features(wide, centers, template_categories)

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
    print(f"有效样本: {len(df_model)}  特征数: {len(feat_cols)}  模板数: {centers.shape[0]}")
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
    final_model, test_metrics = fit_and_eval(
        X_train, y_train, sw_train, X_val, y_val, X_test, y_test, best_params)
    y_pred_test = final_model.predict(X_test)
    test_acc = test_metrics["accuracy"]
    test_f1 = test_metrics["macro_f1"]
    cm = confusion_matrix(y_test, y_pred_test).tolist()
    cls_report = classification_report(
        y_test, y_pred_test,
        target_names=["跌", "震荡", "涨"], zero_division=0, output_dict=True,
    )
    passed = test_f1 > base_f1

    print("\n=== 测试集评估（含相似度特征）===")
    print(f"accuracy: {test_acc:.4f}   macro-F1: {test_f1:.4f}")
    print(f"基线 macro-F1: {base_f1:.4f}  ->  {'达标' if passed else '未达标'}")
    print("混淆矩阵(行=真实, 列=预测, 顺序 跌/震荡/涨):")
    print(np.asarray(cm))
    print(classification_report(y_test, y_pred_test,
                                target_names=["跌", "震荡", "涨"], zero_division=0))

    # 对照实验：去掉 3 维相似度，相同超参重训（控制变量，仅比较特征差异）
    feat_cols_no_sim = [c for c in feat_cols if c not in SIM_COLS]
    _, abl_metrics = fit_and_eval(
        train[feat_cols_no_sim], y_train, sw_train,
        val[feat_cols_no_sim], y_val,
        test[feat_cols_no_sim], y_test, best_params)
    delta_f1 = test_f1 - abl_metrics["macro_f1"]
    print("\n=== 对照实验（去掉 3 维相似度特征，相同超参重训）===")
    print(f"含相似度   macro-F1: {test_f1:.4f}")
    print(f"去掉相似度 macro-F1: {abl_metrics['macro_f1']:.4f}")
    print(f"差值: {delta_f1:+.4f}  -> 相似度特征 {'提供信息' if delta_f1 > 0 else '未带来提升'}")

    # 特征重要性（gain，前 10）
    imp = final_model.booster_.feature_importance(importance_type="gain")
    imp_s = pd.Series(imp, index=feat_cols).sort_values(ascending=False)
    top10 = imp_s.head(10)
    print("\n=== 特征重要性 top10（gain）===")
    for f, v in top10.items():
        print(f"  {f:<16} {v:>10.1f}   {FEATURE_DESC.get(f, '')}")

    # 供 predict.py 参考的样本分布（用于「主要依据」中高低判断）
    feature_reference = {
        "volatility_20d_median": float(train["volatility_20d"].median()),
        "ret_20d_median": float(train["ret_20d"].median()),
        "turnover_rate_median": float(train["turnover_rate"].median()),
        "amount_pct_median": float(train["amount_pct"].median()),
    }

    # 保存模型与报告
    with open(MODEL_FILE, "w", encoding="utf-8") as f:
        f.write(final_model.booster_.model_to_string())
    report = {
        "feature_cols": feat_cols,
        "sim_cols": SIM_COLS,
        "label_map": LABEL_MAP,
        "n_templates": int(centers.shape[0]),
        "template_categories": template_categories,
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
        "ablation": {
            "features_removed": SIM_COLS,
            "macro_f1": float(abl_metrics["macro_f1"]),
            "accuracy": float(abl_metrics["accuracy"]),
            "delta_macro_f1": float(delta_f1),
            "note": "固定其余条件（相同超参/切分/类别权重），仅移除 3 维相似度重训，比较模式库是否提供信息。",
        },
        "feature_importance_top10": {
            f: float(v) for f, v in top10.items()
        },
        "feature_reference": feature_reference,
        "passed": bool(passed),
        "note": "本结果为课程实验中间结果，不构成投资建议。",
    }
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n模型已保存: {MODEL_FILE}")
    print(f"报告已保存: {REPORT_FILE}")


if __name__ == "__main__":
    main()
