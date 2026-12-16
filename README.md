# 多源股票数据采集、预处理与简易量化交易系统

数据采集课程设计（一人一组）。一条单向流水线把「采集 → 预处理 → 建模」串起来，用自采的 K 线、财务、人气数据，训练 LightGBM 三分类模型，判断一只股票随后 5 个交易日大致「涨 / 震荡 / 跌」。

> 本结果仅用于课程学习实验，**不构成任何投资建议**。

## 环境要求

- Python 3.12（实测 3.12.10）
- 依赖安装：`pip install -r requirements.txt`
- 说明：`src/fetch_kline.py` 与 `src/fetch_sentiment.py` 依赖本地通达信前复权日线目录 `data/raw/day/`（体积约 624MB，已 gitignore、不入库），复权因子与人气代理指标据此自算；换机器需先准备该目录。

## 目录结构（任务书附录 A）

```
├── src/                     采集 / 预处理 / 建模脚本
│   ├── select_pool.py       股票池分层抽样
│   ├── fetch_kline.py       K线 + 复权因子采集
│   ├── fetch_finance.py     财务指标采集
│   ├── fetch_sentiment.py   人气代理指标
│   ├── build_panel.py       三源对齐生成宽表
│   ├── label_regions.py     区间标注（未来5日三分类）
│   ├── build_patterns.py    模式识别库（9 模板）
│   ├── build_features.py    特征工程
│   ├── train_lgbm.py        训练/验证/基线/对照实验
│   ├── predict.py           单股预测
│   ├── make_figures.py      生成 output/figures 图表
│   └── make_checks.py       生成 output/checks 校验结果
├── data/raw/                三张原始表 + 股票池 + 本地日线
├── data/processed/          宽表 / patterns.json / 特征表
├── data/progress/           采集缓存与断点进度（gitignore）
├── models/                  lgb_model.txt + model_report.json
├── output/figures/          模板对照图 / 混淆矩阵 / 特征重要性
├── output/checks/           行数 / 缺失率 / 主键 / 无未来函数校验
├── logs/                    采集与训练日志
├── report/                  设计报告与答辩材料
├── config.yaml / requirements.txt / README.md
```

## 执行顺序

### 第一阶段 · 采集

```bash
python src/select_pool.py        # 沪深300分层抽样 30 只 -> data/raw/stock_pool.csv
python src/fetch_kline.py        # 日线行情 + 复权因子 -> data/raw/kline.csv
python src/fetch_finance.py      # 季报/年报财务指标 -> data/raw/finance.csv
python src/fetch_sentiment.py    # 人气代理指标 -> data/raw/sentiment.csv
```

### 第二阶段 · 预处理

```bash
python src/build_panel.py        # 三源对齐、去未来函数 -> data/processed/panel.csv
python src/label_regions.py      # 区间标注（未来5日三分类）-> data/processed/wide.csv
python src/build_patterns.py     # ZigZag 切段 + 涨/跌/震荡各 KMeans -> data/processed/patterns.json
```

### 第三阶段 · 建模

```bash
python src/build_features.py     # 特征工程 -> data/processed/features.csv
python src/train_lgbm.py         # 训练 + Optuna + 基线/对照实验 -> models/lgb_model.txt + model_report.json
python src/predict.py --code 601088 --date 2025-12-31   # 单股三类概率

# 图表与校验（可选）
python src/make_figures.py       # -> output/figures/*.png
python src/make_checks.py        # -> output/checks/data_checks.txt
```

## 文件说明

| 文件/目录              | 用途                                                                                                                 |
| ------------------ | ------------------------------------------------------------------------------------------------------------------ |
| `config.yaml`      | 全部参数（路径 / 缓存 / 输出 / 采集接口 / stage2 预处理 / stage3 建模）                                                                 |
| `requirements.txt` | 依赖清单（akshare / pandas / numpy / scikit-learn / lightgbm / optuna / matplotlib / openpyxl / xlrd，实测 Python 3.12.10） |
| `.gitignore`       | 忽略规则：本地日线 `data/raw/day/`、缓存 `__pycache__/`、采集进度 `data/progress/`、可再生的中间产物（`panel.csv` / `features.csv`）           |
| `src/`             | 全部脚本（脚本名与附录 A 模板一一对应）                                                                                              |
| `data/raw/`        | 三张原始表 `kline.csv` / `finance.csv` / `sentiment.csv`、股票池、本地日线 `day/`                                                |
| `data/processed/`  | `panel.csv`（对齐宽表）、`wide.csv`（含标签）、`patterns.json`（9 模板）、`features.csv`（特征表）                                        |
| `models/`          | `lgb_model.txt`（模型）、`model_report.json`（评估报告 + 对照实验 + 特征重要性）                                                       |
| `output/figures/`  | 模板对照图、混淆矩阵、特征重要性                                                                                                   |
| `output/checks/`   | 行数 / 缺失率 / 主键 / 无未来函数校验结果                                                                                          |
| `logs/`            | 采集与训练日志（`train_lgbm.log` 为交付物，已入库）                                                                                 |
| `report/`          | `设计报告.docx`（数据口径、标签窗口重叠、对照实验负结果等说明）                                                                                |

## 数据来源与合规

- 行情：**前复权价来自本地通达信日线**（`data/raw/day/`）；**未复权收盘价来自新浪财经** `stock_zh_a_hist_sina`；复权因子 = 前复权 ÷ 未复权自算。
- 财务：东方财富业绩报表 `stock_yjbb_em` + 资产负债表 `stock_balance_sheet_by_report_em`。
- 人气：代理指标（换手率 / 成交额分位 / 量比），由本地通达信日线派生（真实关注度历史难以稳定获取，替代理由详见 `report/设计报告.docx`）。
- 仅使用公开、允许访问的接口；请求带可识别 User-Agent；不高频冲击、不并发压测；数据仅用于课程学习，不转售、不再分发、不用于真实交易。

## 关键结果

- 有效样本 **56776** 条（30 股 × 2018-01-02 ~ 2025-12-31），特征 24 维（相似度 3 + 价格 12 + 人气 3 + 财务 6）。
- 模式库为任务书附录 C 的 **9 模板方案**：ZigZag 切段后按涨/跌/震荡归类，同类内 KMeans K=3；模板与查询窗口均 z-score 标准化，相似度按类取最小距离得 3 维。
- 时间切分 70/15/15（按日期先后，不随机）；类别不平衡用 `class_weight=balanced`；Optuna 调优。
- 测试集 **macro-F1 = 0.376**，高于「全预测震荡」基线 0.248，达标（准确率 0.463 仅作参考，因样本不平衡会误导）。
- 对照实验（负结果，如实记录）：去掉 3 维相似度后 macro-F1 = 0.378，反而比含相似度（0.376）**高 0.0015**，且 `sim_*` 未进入特征重要性 top10，说明模式相似度在当前特征组合下未带来增益（原因分析见 `report/设计报告.docx`）。
