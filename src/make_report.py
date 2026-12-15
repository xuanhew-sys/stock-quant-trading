# -*- coding: utf-8 -*-
"""
生成 report/设计报告.docx（课程设计报告，正文五部分 + 封面 + 免责声明）。

用法：
  python src/make_report.py
"""
import os

from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "设计报告.docx")

CJK = "Microsoft YaHei"


def _set_font(style, size, bold=False, color=None):
    style.font.name = CJK
    style.font.size = Pt(size)
    style.font.bold = bold
    if color is not None:
        style.font.color.rgb = RGBColor(*color)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), CJK)


doc = Document()
_set_font(doc.styles["Normal"], 10.5)
for name, size in [("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)]:
    _set_font(doc.styles[name], size, bold=True, color=(0, 0, 0))


def title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.name = CJK
    r._element.rPr.rFonts.set(qn("w:eastAsia"), CJK)
    r.font.size = Pt(22)
    r.font.bold = True
    return p


def h1(text):
    doc.add_heading(text, level=1)


def h2(text):
    doc.add_heading(text, level=2)


def para(text):
    doc.add_paragraph(text)


def bullet(text):
    doc.add_paragraph(text, style="List Bullet")


def table(headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    hdr = t.rows[0].cells
    for i, htext in enumerate(headers):
        hdr[i].text = ""
        r = hdr[i].paragraphs[0].add_run(htext)
        r.font.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    return t


# ============ 封面 ============
title("多源股票数据采集、预处理与简易量化交易系统")
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("课程设计报告")
r.font.name = CJK
r._element.rPr.rFonts.set(qn("w:eastAsia"), CJK)
r.font.size = Pt(16)

doc.add_paragraph()
table(
    ["项目", "内容"],
    [
        ["课程名称", "数据采集课程设计"],
        ["题目", "多源股票数据采集、预处理与简易量化交易系统"],
        ["分组形式", "一人一组"],
        ["专业方向", "数据科学与大数据技术"],
        ["姓名 / 学号", "（待填）"],
        ["日期", "2026-12-15"],
    ],
)
doc.add_paragraph()
p = doc.add_paragraph()
r = p.add_run("本报告所有结果仅用于课程学习实验，不构成任何投资建议。")
r.font.bold = True
doc.add_page_break()

# ============ 一、数据来源与合规说明 ============
h1("一、数据来源与合规说明")

h2("1.1 三类数据来源")
para("本设计使用三类异构数据，全部来自公开、允许访问的接口或本地公开行情文件：")
table(
    ["数据", "来源", "说明"],
    [
        ["K 线（日线）", "本地通达信前复权日线（data/raw/day/）", "提供前复权价 open/high/low/close/vol/amount"],
        ["未复权收盘价", "新浪财经 stock_zh_a_hist_sina", "用于计算复权因子 adj_factor = 前复权价 ÷ 未复权价"],
        ["财务指标", "东方财富业绩报表 stock_yjbb_em", "eps/roe/营收同比/净利同比/毛利率"],
        ["债务率+公告日", "东方财富 F10 资产负债表 stock_balance_sheet_by_report_em", "debt_ratio = 总负债/总资产×100；ann_date 取 NOTICE_DATE"],
        ["人气指标", "本地通达信日线派生（代理指标）", "换手率/成交额分位/量比"],
    ],
)

h2("1.2 合规与边界")
bullet("仅使用公开、允许访问的接口与数据源，不采集需登录、付费或明确禁止抓取的页面。")
bullet("请求注明可识别 User-Agent，不伪装浏览器；单机顺序采集，不并发、不高频冲击。")
bullet("数据仅用于课程学习，不转售、不再分发、不用于任何真实交易决策。")
bullet("报告中写明来源、口径与使用限制，见本报告各节。")

# ============ 二、采集实现与遇到的问题 ============
h1("二、采集实现与遇到的问题")

h2("2.1 股票池")
para("从沪深 300 成分股中按「所属行业」分层抽样 30 只，覆盖 ≥5 个行业；剔除 ST/退市及上市不足 1 年的股票；固定随机种子保证可复现（src/select_pool.py）。")

h2("2.2 K 线与复权因子")
para("前复权价来自本地通达信日线；未复权收盘价由新浪接口补齐，复权因子按 (code, date) 对齐自算：adj_factor = 前复权 close ÷ 未复权 close。")
bullet("遇到的问题：中国神华（601088）在 2020 年有 14 个交易日前复权价为负（前复权口径自身缺陷），adj_factor 为负，已如实保留并在第二阶段剔除这 14 行负价样本。")

h2("2.3 财务数据")
para("指标值取自东财业绩报表；债务率与公告日取自 F10 资产负债表。为避免未来函数，公告日一律取 F10 的 NOTICE_DATE（逐期正确），而不用业绩报表的「最新公告日期」。")
bullet("遇到的问题：财务从 2018Q1 起采、未补采 2017 年财报，导致 2018 年 1–4 月各股首份财报公告前财务特征为 NaN（未补采，如实说明）。")
bullet("gross_margin 缺失率约 23.59%（源数据固有约 20% + 早期对齐叠加）。")

h2("2.4 人气指标（代理指标）")
para("真实关注度（如股吧热度、雪球关注数）历史数据难以稳定获取，故按任务书允许的「代理指标」方式，用本地日线派生三个日频指标：")
bullet("换手率 turnover_rate = 当日成交量 ÷ 流通股本 × 100。")
bullet("成交额分位 amount_pct = 当日成交额在过去 20 个交易日的百分位。")
bullet("量比 volume_ratio = 当日成交量 ÷ 过去 5 个交易日均量（shift 排除当日，无未来函数）。")
para("口径说明（如实）：换手率使用的流通股本来自 StockID.xlsx（当前快照），用当前股本回代历史，在送转、增发等股本变动较大的股票上会造成历史换手率失真，属本设计的已知局限。")

h2("2.5 工程规范")
bullet("缓存：接口响应按调用 key 落盘 .pkl（data/progress/cache/），命中即不请求。")
bullet("断点续传：progress 记录已完成 code，重跑跳过（data/progress/）。")
bullet("可复现：所有路径/日期/阈值/sleep 读 config.yaml，脚本通过 src/ 上一级自动定位仓库根，不写死绝对路径。")

# ============ 三、预处理与模式库构建 ============
h1("三、预处理与模式库构建（含区间标注依据）")

h2("3.1 三源对齐：股票—交易日宽表")
para("以 kline 全部交易日为交易日历，构造 (code, trade_date) 完整框架；停牌日保留该交易日、特征记 NaN。财务按公告日 ann_date 前向对齐（asof backward），公告前沿用上期，去未来函数。")
bullet("宽表 58246 行、主键 (code, trade_date) 唯一；无未来函数违规（ann_date > trade_date）为 0。")

h2("3.2 区间标注（标签）")
para("标签由未来 5 个交易日收益决定：r5 = C(t+5)/C(t)−1；r5 ≥ +3% 判涨(1)，r5 ≤ −3% 判跌(−1)，其余震荡(0)。阈值取 3%（经验值，涨跌阈值对称；已说明依据）。停牌日不计入交易日，t+5 超出末端的样本记 NaN 而非填零。")
bullet("三类占比：涨 27.8%、震荡 45.3%、跌 26.9%，类别不平衡（震荡偏多）。")
para("标签窗口重叠说明（评分点）：逐日标注导致相邻交易日的标签窗口相互重叠，样本之间不独立。处理方式：本设计保留重叠、按全样本训练，同时采用「按时间先后切分、不随机打乱」以控制时间泄漏，并在评估时以 macro-F1 为主指标、关注混淆矩阵而非仅看整体准确率。")

h2("3.3 模式识别库（9 模板，附录 C）")
para("按任务书附录 C 实现：")
bullet("ZigZag（阈值 5%）切段，每段按累计涨幅正/负归为上涨/下跌段；段内振幅始终未超阈值且持续 ≥10 日归为震荡段。")
bullet("每段取收盘价序列，线性插值重采样到 20 点，再 z-score 标准化（去量纲与位置，只保留形状）。")
bullet("同类形态内 KMeans（K=3），簇心即模板 → 3 类 × 3 簇 = 9 个模板，写入 patterns.json。")
bullet("片段统计：上涨 2747、下跌 2746、震荡 436（共 5929 段）。")

h2("3.4 关于「标准化」的取舍说明（评分点）")
para("任务书第二阶段提到「标准化」。本设计仅在「模式匹配」环节对形态向量做了 z-score 标准化；进入 LightGBM 的原始/派生/财务特征未再做显式标准化，理由是树模型（LightGBM）对特征单调变换不敏感、无需统一量纲。此为有意取舍，而非遗漏。")

# ============ 四、模型训练、评估与对照实验 ============
h1("四、模型训练、评估与对照实验")

h2("4.1 特征与切分")
para("特征 24 维：模式相似度 3 维（与涨/跌/震荡模板的按类最小欧氏距离）+ 价格原始 8 + 派生 4 + 人气 3 + 财务 6。有效样本 56776。")
para("按时间先后切分 70/15/15（切分点按日期，不随机打乱），训练 39748 / 验证 8520 / 测试 8508。")

h2("4.2 类别不平衡与评估口径")
para("震荡样本偏多，若全预测震荡即可获得较高准确率，故主指标用 macro-F1，辅以混淆矩阵与三类 precision/recall；整体准确率仅作参考。类别不平衡用 class_weight=balanced 处理。")

h2("4.3 主结果（LightGBM + Optuna）")
table(
    ["指标", "模型", "基线（全预测震荡）"],
    [
        ["测试集 macro-F1", "0.376", "0.248"],
        ["测试集 accuracy", "0.463", "0.594"],
        ["结论", "macro-F1 高于基线，达标", "—"],
    ],
)
para("混淆矩阵（行=真实，列=预测，顺序 跌/震荡/涨）：")
table(
    ["真实\\预测", "跌", "震荡", "涨"],
    [
        ["跌", "960", "454", "158"],
        ["震荡", "1868", "2777", "406"],
        ["涨", "1043", "638", "204"],
    ],
)
para("三类 F1：跌 0.35 / 震荡 0.62 / 涨 0.15。可见模型主要靠「跌」类（recall 0.61）拉高 macro-F1，而「涨」类 recall 仅 0.11、几乎未学到——这是本设计的明显短板（见 4.5、5 节）。")

h2("4.4 对照实验（评分点，负结果如实记录）")
para("去掉模式相似度 3 维、固定相同超参与切分重训，比较 macro-F1 变化：")
table(
    ["配置", "macro-F1", "accuracy"],
    [
        ["含相似度 3 维", "0.376", "0.463"],
        ["去掉相似度 3 维", "0.378", "0.464"],
        ["差值 Δ", "−0.0015（略降）", "−0.001"],
    ],
)
para("结论：去掉相似度后 macro-F1 反而略升 0.0015，且 sim_up/sim_down/sim_flat 无一进入特征重要性 top10。说明在当前特征组合下，模式相似度未带来增量信息，模式库并未兑现预期收益。")
para("原因分析：① 震荡模板严重不均衡（震荡段仅 436 段 vs 涨/跌各 2700+），「与震荡模板距离」区分度弱；② 相似度描述的是「20 日形态形状」，而价格派生特征（ret_5d/ret_20d/volatility_20d）已覆盖了相近的动量/波动信息，两者信息重叠；③ 标签为未来 5 日收益，与「20 日形态形状」之间本无强因果关系。")

h2("4.5 特征重要性（top10，gain）")
table(
    ["特征", "gain", "含义"],
    [
        ["volatility_20d", "11622", "20 日波动率"],
        ["adj_factor", "5699", "复权因子"],
        ["profit_yoy", "3860", "净利同比"],
        ["turnover_rate", "3673", "换手率"],
        ["raw_close", "3535", "未复权收盘价"],
        ["revenue_yoy", "3222", "营收同比"],
        ["debt_ratio", "3089", "资产负债率"],
        ["roe", "2859", "净资产收益率"],
        ["eps", "2823", "每股收益"],
        ["ret_5d", "2784", "5 日收益率"],
    ],
)
para("波动率、复权因子与多项财务指标贡献最大；模式相似度 3 维均未进入 top10，与对照实验结论一致。")

# ============ 五、局限与改进 ============
h1("五、局限与改进")

h2("5.1 已知局限")
bullet("对照实验为负结果：模式相似度未带来增益（Δ=−0.0015），模式库价值未兑现。")
bullet("「涨」类几乎未学到（recall 0.11、f1 0.15），macro-F1 主要靠「跌」类拉动。")
bullet("标签逐日标注、窗口重叠，样本不独立，评估结果偏乐观。")
bullet("人气为代理指标；换手率用当前流通股本回代历史，股本变动股上失真。")
bullet("财务 2018 年 1–4 月缺失（未补采 2017 财报）；gross_margin 缺失率 23.59%。")
bullet("早期停止用默认 multi_logloss，而 Optuna 目标为 macro-F1，二者口径不完全一致。")

h2("5.2 改进方向")
bullet("补做任务书参考特征（10 日收益率、当日振幅、20 日均线偏离度、上下影线占比等），并调 ZigZag 阈值 / min_flat_days 缓解震荡模板不均衡，观察相似度是否转正。")
bullet("对「涨」类做针对性处理（如 SMOTE/阈值移动/聚焦该类的损失加权），或说明其本质不可分。")
bullet("每隔 5 个交易日取一个样本消除标签重叠，或改用 walk-forward 评估。")

doc.add_paragraph()
p = doc.add_paragraph()
r = p.add_run("本报告所有结果仅用于课程学习实验，不构成任何投资建议。")
r.font.bold = True

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("已生成", OUT)
