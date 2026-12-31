# 《开源人工智能》课程作业提交说明（题目 2）

- 题目：面向 AI 写作场景“去 AI 味”：文本 AI 检测、去 AI 特征攻防研究
- 作者：吕俊熙
- 学号：202408060134
- 仓库：https://github.com/yclv9921-cloud/ai-text-audit
- 日期：2026-12-31

## 提交内容

### 1. 实验脚本

- `src/build_dataset.py`：从 HC3-Chinese open_qa 抽样人类/ChatGPT 文本；
- `src/generate_qwen_groups.py`：用 Qwen2.5-7B 生成回答、同义改写、去 AI 味改写；
- `src/run_detectors.py`：运行两个开源中文 AI 文本检测器；
- `src/watermark_generate.py`：GPT-2 中文水印生成；
- `src/rewrite_watermarked.py`：Qwen 去 AI 味改写水印文本；
- `src/watermark_evaluate.py`：水印 z-score / 检出率；
- `src/evaluate.py`：检测指标、规避率、改写相似度；
- `src/extension.py`：阈值敏感性、检测器一致性；
- `src/analyze.py`：图表与摘要；
- `src/deai_tool.py`：“去 AI 味”辅助工具原型。

### 2. 对照测试数据

- `data/processed/hc3_sample.jsonl`：20 组 HC3 人类 / ChatGPT 文本；
- `data/generated/qwen_groups.jsonl`：20 组 Qwen 原始 / 改写文本；
- `data/processed/detector_texts.jsonl`：100 条检测文本；
- `data/predictions/detector_scores.jsonl`：两个检测器的 200 条分数；
- `data/generated/watermark_generation.jsonl`：20 组水印 / 非水印文本；
- `data/generated/watermark_rewritten.jsonl`：20 条改写文本。

HC3 原始数据 `data/raw/hc3_open_qa.jsonl` 体积较大且为原始来源数据，不提交；提交抽样后的 20 组。

### 3. 对比图表

- `reports/figures/fig1_detection_rates.png`：各文本组检出率；
- `reports/figures/fig2_score_distributions.png`：AI 概率分布；
- `reports/figures/fig3_evasion_rates.png`：改写前后的检出率；
- `reports/figures/fig4_watermark_zscore.png`：水印 z-score；
- `reports/figures/fig5_teacher_workflow.png`：教师端研判流程。

### 4. 报告与参考文献

- `reports/analysis_report.md`：主分析报告；
- `reports/multimodal_workflow.md`：教师端多模态 / 多源证据研判流程；
- `reports/risk_ethics.md`：风险、伦理与边界分析；
- `docs/REFERENCES.md`：参考文献；
- `reports/metrics/`：指标表和摘要。

### 5. 数据来源

- HC3-Chinese：https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese（CC-BY-SA-4.0）；
- Qwen2.5-7B：本地 Ollama 部署；
- 检测器与 GPT-2 模型：见 `docs/SOURCES.md`。

数据仅用于课程研究，不可商用；不使用任何真实学生隐私材料。
