# 数据与模型来源

## 1. 人类 / ChatGPT 文本

- 数据集：Hello-SimpleAI/HC3-Chinese（Human ChatGPT Comparison Corpus）
- 页面：https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese
- 许可：CC-BY-SA-4.0
- 使用文件：`open_qa.jsonl`
- 抽样：从 `open_qa` 中筛选人类答案 80~900 字、ChatGPT 答案 100~900 字的样本，随机种子 42，取 20 组。
- 用途：人类文本与 ChatGPT 文本作为基线组。

## 2. 本地开源大模型

- 模型：Qwen2.5-7B-Instruct
- 部署：Ollama 本地部署
- 用途：
  - 生成 Qwen 回答（AI 原始组）；
  - 按“同义改写”和“去 AI 味”两种 prompt 改写；
  - 对水印文本做去 AI 味改写。
- 模型来源：https://ollama.com/library/qwen2.5

## 3. 开源中文 AI 文本检测器

| 名称 | 模型 | 用途 |
|---|---|---|
| Hello-SimpleAI | `Hello-SimpleAI/chatgpt-detector-roberta-chinese` | ChatGPT 中文文本检测；BERT 分类器 |
| Mokawa-AIGC | `mokawa3018/cmj-chinese-aigc-text-detector` | 中文 AIGC 文本检测；BERT 分类器，Apache-2.0 |

两个模型均为 BERT 架构，二分类：人类 / AI（ChatGPT 或 AIGC）。模型权重通过 HF Mirror 下载，保存在 `models/`，不提交 Git。

## 4. 水印实验模型

- 模型：`uer/gpt2-chinese-cluecorpussmall`（中文 GPT-2）
- 用途：使用经典 green-list 文本水印生成水印文本 / 非水印文本，再用 Qwen 改写，测量水印 z-score 与检测率变化。
- 水印实现：HuggingFace Transformers 的 `WatermarkingConfig` / `WatermarkLogitsProcessor` / `WatermarkDetector`。
- 参数：`bias=2.5`，`seeding_scheme="selfhash"`，z 阈值 3.0。

## 5. 复现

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
python src/analyze.py
```

HC3 原始文件下载说明：`data/raw/hc3_open_qa.jsonl` 由 `docs/SOURCES.md` 中的 HF 链接获取，未提交到仓库；`data/processed/hc3_sample.jsonl` 是 20 条抽样结果，可提交。
