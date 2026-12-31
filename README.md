# ai-text-audit：文本 AI 检测与“去 AI 味”攻防研究

作者：吕俊熙（202408060134）

《开源人工智能》课程作业（题目 2）：面向 AI 写作场景的文本检测、改写规避对照实验、教师端多模态研判流程与风险伦理分析。

> 本研究仅用于课程学习和防御性评估，不用于规避学术诚信审查。检测结果只能作为线索，不能单独作为作弊认定依据。

## 结果摘要

- 样本：20 条人类文本 + 20 条 ChatGPT 文本 + 20 条 Qwen2.5-7B 文本 + 20 条同义改写 + 20 条“去 AI 味”改写；
- 两个开源中文检测器：Hello-SimpleAI、Mokawa-AIGC；
- Hello-SimpleAI：human vs AI 的 F1 = **0.974**，人类误报率 0%；
- Mokawa-AIGC：human vs AI 的 F1 = **0.968**，人类误报率 5%；
- “去 AI 味”改写后：Hello-SimpleAI 检出率 1.00 → 0.90；Mokawa-AIGC 0.95 → 1.00（未稳定降低）；
- 水印实验：加水印文本检出率 90%，未加水印 30%，Qwen 改写后 40%；平均 z-score 8.23 → 2.67；
- 结论：检测器在域内样本上很强，但阈值饱和、误报/漏报和改写鲁棒性仍是问题；水印也会被改写削弱。教师端应使用多源证据和人工研判。

详细报告：

- [分析报告](reports/analysis_report.md)
- [教师端多模态 / 多源证据研判流程](reports/multimodal_workflow.md)
- [风险、伦理与边界分析](reports/risk_ethics.md)
- [检测器与改写指标](reports/metrics/analysis_summary.md)
- [水印指标](reports/metrics/watermark_summary.md)

![检测器检出率](reports/figures/fig1_detection_rates.png)

![教师端研判流程](reports/figures/fig5_teacher_workflow.png)

## 项目结构

```text
ai-text-audit/
├── README.md
├── SUBMISSION.md
├── LICENSE
├── requirements.txt
├── prompts/
│   ├── answer_system.txt
│   ├── rewrite_paraphrase.txt
│   └── rewrite_deai.txt
├── src/
│   ├── download_models.py
│   ├── download_hc3.py
│   ├── build_dataset.py
│   ├── generate_qwen_groups.py
│   ├── build_detector_dataset.py
│   ├── run_detectors.py
│   ├── watermark_generate.py
│   ├── rewrite_watermarked.py
│   ├── watermark_evaluate.py
│   ├── evaluate.py
│   ├── extension.py
│   ├── analyze.py
│   └── deai_tool.py
├── data/
│   ├── raw/                 # HC3 原始数据，不提交
│   ├── processed/           # 抽样和检测集
│   ├── generated/           # Qwen / 水印生成结果
│   └── predictions/         # 检测器分数
├── reports/
│   ├── analysis_report.md
│   ├── multimodal_workflow.md
│   ├── risk_ethics.md
│   ├── figures/
│   └── metrics/
└── docs/
    ├── SOURCES.md
    ├── COMPLIANCE.md
    ├── data_card.md
    ├── REFERENCES.md
    └── tool_design.md
```

## 快速开始

```powershell
pip install -r requirements.txt
python src/download_models.py
python src/download_hc3.py
python src/build_dataset.py
python src/generate_qwen_groups.py
python src/build_detector_dataset.py
python src/run_detectors.py
python src/watermark_generate.py
python src/rewrite_watermarked.py
python src/watermark_evaluate.py
python src/evaluate.py
python src/extension.py
python src/analyze.py
```

`src/generate_qwen_groups.py` 和 `src/rewrite_watermarked.py` 需要本地 Ollama 与 `qwen2.5:7b`：

```powershell
ollama list
```

## 数据与模型

- 人类 / ChatGPT 文本：Hello-SimpleAI/HC3-Chinese（CC-BY-SA-4.0）；
- AI 文本：Qwen2.5-7B-Instruct，Ollama 本地部署；
- 检测器：`Hello-SimpleAI/chatgpt-detector-roberta-chinese`、`mokawa3018/cmj-chinese-aigc-text-detector`；
- 水印模型：`uer/gpt2-chinese-cluecorpussmall`；
- 水印参数：`bias=2.5`，`seeding_scheme=selfhash`，z 阈值 3.0。

详细来源见 [docs/SOURCES.md](docs/SOURCES.md)。模型权重较大，未提交仓库；运行 `src/download_models.py` 可重新获取。

## “去 AI 味”辅助工具

`src/deai_tool.py` 是一个命令行研究原型：

```powershell
python src/deai_tool.py --text "这是一段 AI 生成的文字。" --mode deai
python src/deai_tool.py --file input.txt --mode paraphrase --out output.txt
```

- `paraphrase`：同义改写；
- `deai`：减少模板化连接词、调整句长、增加口语化转折；
- 工具仅用于课程研究与防御性评估，不承诺“绕过检测”；
- 设计说明见 [docs/tool_design.md](docs/tool_design.md)。

## 主要局限

- 样本量小（每组 20 条），不是大规模基准；
- 两个检测器都是在特定数据上训练的 BERT 分类器，跨模型/跨领域时可能失效；
- HC3 人类文本与 ChatGPT 文本来自问答场景，不能代表所有写作场景；
- 水印模型较小，生成文本质量有限，存在重复；
- “去 AI 味”prompt 是一种特定改写策略，其他策略可能得到不同结果。
