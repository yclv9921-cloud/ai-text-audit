# 数据卡（Data Card）

## 基本信息

- 数据集：HC3-Chinese open_qa 抽样 + Qwen2.5-7B 生成文本
- 版本：v1.0
- 规模：
  - 人类文本 20 条（来自 HC3 open_qa）
  - ChatGPT 文本 20 条（来自 HC3 open_qa）
  - Qwen 原始回答 20 条
  - Qwen 同义改写 20 条
  - Qwen 去 AI 味改写 20 条
  - 水印实验：加水印文本 20 条、未加水印文本 20 条、去 AI 味改写文本 20 条
- 语言：中文
- 许可：HC3 为 CC-BY-SA-4.0；Qwen 输出按模型许可使用；模型与数据使用均注明来源。

## 字段

`data/processed/detector_texts.jsonl`：

| 字段 | 说明 |
|---|---|
| id | 唯一 ID |
| base_id | 对应 HC3 样本 ID |
| group | human / chatgpt / qwen / qwen_paraphrase / qwen_deai |
| text | 待检测文本 |

`data/generated/qwen_groups.jsonl`：

| 字段 | 说明 |
|---|---|
| id | HC3 ID |
| question | HC3 问题 |
| qwen_answer | Qwen 原始回答 |
| qwen_paraphrase | 同义改写 |
| qwen_deai | 去 AI 味改写 |

## 采集与生成

- 人类/ChatGPT：HC3-Chinese `open_qa` 随机抽样；
- Qwen：本地 Ollama 生成，temperature=0.8，seed=42；
- 同义改写：temperature=0.7，seed=43；
- 去 AI 味改写：temperature=0.7，seed=44；
- 水印：中文 GPT-2，bias=2.5，selfhash。

## 已知偏差

- HC3 为问答场景，与论文、报告、邮件等写作场景不同；
- 样本量小；
- 人类文本的写作水平、领域、长度与 Qwen 文本不完全匹配；
- Qwen 输出包含事实错误，但本实验关注“风格检测”，不评价事实正确性；
- 去 AI 味 prompt 的选择会影响实验结果，其他 prompt 可能得到不同规避率。
