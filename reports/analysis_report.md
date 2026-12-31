# 面向 AI 写作场景“去 AI 味”：文本 AI 检测、去 AI 特征攻防研究

> 作者：吕俊熙（202408060134）  
> 课程：《开源人工智能》  
> 仓库：https://github.com/yclv9921-cloud/ai-text-audit  
> 日期：2026-12-31

## 摘要

本文围绕 AI 写作场景中的文本检测与“去 AI 味”改写，完成了一组可复现的对照实验。实验使用 HC3-Chinese 的 20 组人类 / ChatGPT 问答文本，并用本地 Qwen2.5-7B 生成 20 条回答、20 条同义改写和 20 条“去 AI 味”改写；使用 Hello-SimpleAI 与 Mokawa-AIGC 两个开源中文 BERT 检测器进行测试，同时用中文 GPT-2 和经典 green-list 水印做水印识别实验。

结果显示：两个检测器在域内样本上表现很强（human vs all AI 的 F1 分别为 0.974 和 0.968，人类误报率分别为 0% 和 5%）；但“去 AI 味”改写并没有稳定降低检出率——Hello-SimpleAI 的检出率从 1.00 降到 0.90，Mokawa-AIGC 反而从 0.95 升到 1.00。水印实验中，加水印文本的检测率为 90%，未加水印文本为 30%，Qwen 改写后为 40%；平均 z-score 从 8.23 降到 2.67，说明水印确实会被改写削弱，但并非完全消失，同时未加水印样本存在明显误报。

本文进一步分析了检测器的误报、漏报、阈值饱和、跨模型泛化和可解释性问题，设计了一个仅用于研究与防御性评估的“去 AI 味”命令行原型，并提出教师端“多源证据 + 人工研判 + 学生申诉”的多模态研判流程。结论是：文本检测和水印都只能作为线索，不能单独作为作弊认定依据。

## 1 背景与目标

大模型使写作效率大幅提升，也使“文本是否由 AI 生成”成为教学评价中的新问题。与此同时，围绕检测器的“去 AI 味”改写、同义改写、翻译和人工润色不断出现。检测与规避之间形成攻防关系：

- 检测器希望判断文本是否由机器生成；
- 改写工具希望降低文本的“机器感”；
- 教师需要在学业评价、学生权益和技术证据之间做平衡。

本项目不试图提供“保证绕过检测”的产品，而是通过对照实验回答三个问题：

1. 开源中文检测器在本实验样本上表现如何？
2. “同义改写”和“去 AI 味”改写会怎样影响检测器和水印识别？
3. 教师端应该如何设计更稳健、更公平的研判流程？

## 2 检测器原理与相关工作

### 2.1 基于分类器的文本检测

这类检测器通常用 BERT、RoBERTa、DeBERTa 等预训练语言模型，在“人类文本 / AI 文本”二分类数据上微调。输入文本经过 tokenizer 后送入模型，输出 AI 类别的概率。优点是实现简单、在训练分布内准确率高；缺点是：

- 依赖训练数据的模型、领域、语言和写作风格；
- 对分布外模型和领域泛化有限；
- 输出概率不等于“作弊概率”；
- 通常缺乏可解释证据。

本实验使用两个中文 BERT 分类器：

- `Hello-SimpleAI/chatgpt-detector-roberta-chinese`：在 HC3-Chinese 数据上训练，标签为 Human / ChatGPT；
- `mokawa3018/cmj-chinese-aigc-text-detector`：中文 AIGC 检测器，标签为 human / AI，Apache-2.0。

### 2.2 基于统计特征的检测

另一类方法是利用语言模型的困惑度（perplexity）、burstiness、句长分布、重复率、连接词模式等统计特征。AI 文本往往具有较低困惑度、较均匀的句长和较强的模板化结构；但这些特征很容易受到文体、领域、语言背景和改写的影响，因此单独使用时误报风险较高。本文没有把统计检测器作为主检测器，而是在“检测器缺陷”部分讨论其局限。

### 2.3 文本水印

经典 green-list 水印在生成时把词表按哈希分为“绿色 / 红色”两组，并对绿色 token 增加 logits 偏置。检测时统计绿色 token 的比例，计算 z-score；z-score 高于阈值则判定为带水印。水印的优势是不需要额外的检测模型，缺点是对改写、翻译、截断、模型替换和低熵文本敏感。

本实验使用 HuggingFace Transformers 的 `WatermarkingConfig`、`WatermarkLogitsProcessor` 和 `WatermarkDetector`，在中文 GPT-2 上生成水印 / 非水印文本，再用 Qwen 做去 AI 味改写。

## 3 实验设计

### 3.1 数据

从 HC3-Chinese 的 `open_qa` 子集中筛选问题、人类答案和 ChatGPT 答案长度合适的样本，随机种子 42，抽取 20 组。AI 文本使用本地 Qwen2.5-7B 生成，形成三组：

| 组别 | 数量 | 来源 |
|---|---:|---|
| human | 20 | HC3-Chinese 人类答案 |
| chatgpt | 20 | HC3-Chinese ChatGPT 答案 |
| qwen | 20 | Qwen2.5-7B 回答 |
| qwen_paraphrase | 20 | Qwen 对 qwen 答案做同义改写 |
| qwen_deai | 20 | Qwen 对 qwen 答案做“去 AI 味”改写 |

水印实验独立使用 20 个问题，由中文 GPT-2 生成 20 条加水印文本和 20 条未加水印文本，再用 Qwen 对水印文本做去 AI 味改写。

### 3.2 模型与 prompt

- 生成 / 改写模型：`qwen2.5:7b`，Ollama 本地部署；
- 生成参数：temperature=0.8，seed=42；
- 同义改写：temperature=0.7，seed=43；
- 去 AI 味改写：temperature=0.7，seed=44；
- prompt 见 `prompts/answer_system.txt`、`prompts/rewrite_paraphrase.txt`、`prompts/rewrite_deai.txt`。

“去 AI 味”prompt 要求：句子长短错落、减少“首先/其次/最后”等模板化连接词和整齐排比、适当加入口语化转折和具体细节、保留原意、不增加新事实。

### 3.3 水印参数

- 模型：`uer/gpt2-chinese-cluecorpussmall`；
- 水印：green-list，bias=2.5，seeding_scheme=selfhash；
- 检测阈值：z > 3.0；
- 生成参数：temperature=0.8，top_p=0.9，max_new_tokens=100。

### 3.4 指标

- 检测指标：accuracy、precision、recall、F1、AUC；
- 分组检出率：被判为 AI 的比例；
- 规避效果：改写前后的检出率变化；
- 水印指标：平均 z-score、检出率、green fraction；
- 改写保真度：3-gram Jaccard 相似度（只作为粗略参考）；
- 拓展指标：阈值敏感性、两个检测器的一致率。

## 4 实验结果

### 4.1 检测器总体表现

把 human 作为负类、AI 文本作为正类，在 0.5 阈值下评估。`human_vs_all_ai` 包含 ChatGPT、Qwen、Qwen 同义改写和 Qwen 去 AI 味四组 AI 文本。

| 检测器 | 范围 | n | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Hello-SimpleAI | human vs all AI | 100 | 0.960 | 1.000 | 0.950 | 0.974 | 0.999 |
| Hello-SimpleAI | human vs Qwen 家族 | 80 | 0.950 | 1.000 | 0.933 | 0.966 | 0.998 |
| Hello-SimpleAI | human vs ChatGPT | 40 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Mokawa-AIGC | human vs all AI | 100 | 0.950 | 0.987 | 0.950 | 0.968 | 0.997 |
| Mokawa-AIGC | human vs Qwen 家族 | 80 | 0.975 | 0.983 | 0.983 | 0.983 | 0.999 |
| Mokawa-AIGC | human vs ChatGPT | 40 | 0.900 | 0.944 | 0.850 | 0.895 | 0.990 |

两个检测器在 all AI 上的 F1 都在 0.97 左右，AUC 接近 1。需要注意，这是在小样本、域内数据上的结果，不能说明它们在真实课堂、跨领域、跨模型文本上同样可靠。

### 4.2 各组检出率

| 检测器 | human | chatgpt | qwen | qwen_paraphrase | qwen_deai |
|---|---:|---:|---:|---:|---:|
| Hello-SimpleAI | 0.00 | 1.00 | 1.00 | 0.90 | 0.90 |
| Mokawa-AIGC | 0.05 | 0.85 | 0.95 | 1.00 | 1.00 |

人类误报率：Hello-SimpleAI 为 0%，Mokawa-AIGC 为 5%。ChatGPT 组中，Mokawa-AIGC 有 15% 漏报；Qwen 组中，Mokawa-AIGC 有 5% 漏报。

![不同检测器在各文本组上的 AI 检出率](figures/fig1_detection_rates.png)

![AI 概率分布](figures/fig2_score_distributions.png)

![去 AI 味改写对检测结果的影响](figures/fig3_evasion_rates.png)

### 4.3 “去 AI 味”改写的影响

| 检测器 | 原始检出率 | 同义改写 | 去 AI 味 | 绝对变化（去 AI 味） |
|---|---:|---:|---:|---:|
| Hello-SimpleAI | 1.00 | 0.90 | 0.90 | -0.10 |
| Mokawa-AIGC | 0.95 | 1.00 | 1.00 | +0.05 |

这是一个与直觉不完全一致的结果：

- Hello-SimpleAI 的检出率只下降了 10 个百分点，仍为 90%；
- Mokawa-AIGC 的检出率没有下降，反而从 95% 升到 100%；
- 两种改写都明显改变了文字（3-gram Jaccard 均值：同义改写 0.409，去 AI 味 0.277），但并没有稳定逃过检测。

可能原因包括：

1. 两个检测器在 Qwen 文本上高度自信，改写后的概率仍在 0.9 以上；
2. 去 AI 味 prompt 可能引入了新的“模板化”特征（如口语化套话、固定转折），检测器仍然识别为 AI；
3. 样本量小，单条样本的分数变化就会明显改变检出率；
4. 检测器训练数据与 Qwen 输出分布接近，简单的词汇改写不足以改变整体统计特征。

这说明“去 AI 味”不是一个稳定的“绕过”手段；改写工具和检测器的效果都高度依赖模型、数据、prompt 和阈值。

### 4.4 水印识别结果

| 变体 | n | 平均 z-score | 中位 z-score | 检出率（z>3） | 平均 green fraction |
|---|---:|---:|---:|---:|---:|
| 加水印 | 20 | 8.225 | 7.852 | 0.900 | 0.6195 |
| 未加水印 | 20 | 1.864 | 1.662 | 0.300 | 0.3315 |
| Qwen 去 AI 味改写 | 20 | 2.669 | 2.666 | 0.400 | 0.3578 |

结果说明：

- 水印显著提高了 z-score，加水印文本检出率为 90%；
- 改写后平均 z-score 从 8.23 降到 2.67，检出率从 90% 降到 40%，水印被明显削弱；
- 但未加水印文本也有 30% 检出率，说明水印检测存在较高误报，不能单独作为证据；
- 改写后仍有 40% 检出率，说明水印信号没有完全消失，残余信号可能来自改写不彻底或文本统计特征；
- 水印模型是较小的中文 GPT-2，生成文本存在重复和质量问题，因此该实验只用于检验水印信号，不评价文本质量。

![水印检测在改写前后的变化](figures/fig4_watermark_zscore.png)

### 4.5 拓展：阈值敏感性与检测器一致性

阈值敏感性方面，把阈值从 0.3 调到 0.7，检出率几乎不变：Hello-SimpleAI 的 human 始终为 0、qwen 始终为 1、qwen_deai 始终为 0.9；Mokawa-AIGC 的 human 为 0.05 / 0.05 / 0.00，qwen 始终为 0.95，qwen_deai 始终为 1.00。说明两个模型输出的概率大量集中在 0 和 1 附近，存在“阈值饱和”，仅靠调阈值不能解决误报/漏报问题。

两个检测器在 0.5 阈值下的一致率：

| 组别 | n | 一致率 | 都判 AI | 都判 human |
|---|---:|---:|---:|---:|
| human | 20 | 0.95 | 0 | 19 |
| chatgpt | 20 | 0.85 | 17 | 0 |
| qwen | 20 | 0.95 | 19 | 0 |
| qwen_paraphrase | 20 | 0.90 | 18 | 0 |
| qwen_deai | 20 | 0.90 | 18 | 0 |

一致率高并不等于结论正确：两个检测器可能在相同数据偏差上“一起错”。教师端应把一致性作为参考，而不是替代人工判断。

## 5 检测工具的缺陷与边界

### 5.1 误报

本实验的人类误报率较低（0% / 5%），但样本来自 HC3 问答，与检测器训练数据接近，不能代表真实课堂。文献和本实验共同提示：

- 非母语写作者、正式文体、模板化公文、技术文档可能被误判；
- 经过翻译、润色、语法检查的文本可能改变分数；
- 短文本、低熵文本更难判断；
- 不同检测器对同一文本可能给出不同结论。

### 5.2 漏报

- 不同大模型、不同温度、不同 prompt 生成的文本可能逃过检测；
- 同义改写、翻译、人工润色、混合写作可能降低检出率；
- 检测器训练数据之外的领域和模型容易漏报；
- 本实验中 Mokawa-AIGC 对 ChatGPT 有 15% 漏报。

### 5.3 易被绕过

“去 AI 味”改写、同义改写、翻译、分段、混合人工文本等都可能改变检测信号。本实验中的改写没有稳定逃过两个检测器，但这不意味着其他改写策略无效；相反，它说明防御和规避是持续对抗的过程，不能依赖单一检测器。

### 5.4 水印的脆弱性

水印会被改写、翻译、截断、模型替换、低熵文本削弱。本实验中改写使平均 z-score 从 8.23 降到 2.67，说明水印对改写敏感；但未加水印样本也有 30% 检出率，说明水印检测本身也有误报。

### 5.5 可解释性不足

检测器只给出“AI 概率”，不能告诉教师哪一句、哪个特征、为什么像 AI。把概率直接等同于作弊概率，是不科学的。

## 6 “去 AI 味”辅助工具设计

`src/deai_tool.py` 是一个命令行研究原型，提供两种模式：

- `paraphrase`：同义改写，保持原意和结构；
- `deai`：减少模板化连接词、调整句长、增加口语化转折和具体细节。

工具设计原则：

1. **明确研究用途**：启动时打印“仅供课程研究和防御性评估”；
2. **不承诺绕过检测**：不提供“保证通过”的话术；
3. **保留原意**：不改写事实、引用、数据和结论；
4. **保留前后版本**：建议用户保存原稿和改写稿，作为过程材料；
5. **可审计**：输出、prompt、模型和参数可以记录；
6. **不隐蔽**：课程使用时应遵守 AI 使用披露政策。

详细设计见 `docs/tool_design.md`。

## 7 教师端多模态 / 多源证据研判流程

教师端不能只看检测器分数。本文设计了“触发 → 多源证据采集 → 交叉验证 → 学生说明 → 分级研判 → 处置与记录”的流程，证据包括：

- 文本信号：多检测器、水印、文本统计特征；
- 过程证据：版本历史、草稿、提纲、引用材料；
- 现场/口头证据：口头答辩、现场写作、概念解释；
- 多模态材料：图片、音频、视频、代码仓库、演示文稿；
- 背景与公平性：语言背景、课程 AI 政策、既往写作风格。

流程强调：检测结果只作为线索；高后果决定必须人工复核，并给学生申诉机会。完整设计见 `reports/multimodal_workflow.md` 和 `reports/figures/fig5_teacher_workflow.png`。

## 8 风险、伦理与边界

文本检测和水印涉及误伤、隐私、群体偏差、监控、技术决定论和攻防升级等风险。具体讨论见 `reports/risk_ethics.md`。核心建议是：

- 不把检测器输出作为唯一证据；
- 不进行无感、持续的过程监控；
- 对非母语、正式文体、技术写作者保持公平；
- 课程层面明确 AI 使用政策；
- 对“去 AI 味”工具做伦理约束，优先用于教育和防御；
- 高后果决定保留复核和申诉。

## 9 局限

1. 样本量小（每组 20 条），统计功效有限；
2. 人类/ChatGPT 文本来自 HC3 问答场景，与论文、报告、邮件等场景不同；
3. 两个检测器都是特定数据上训练的 BERT 分类器，跨领域/跨模型泛化有限；
4. 只评估了 Qwen2.5-7B 和中文 GPT-2，不能代表所有模型；
5. 水印模型较小，生成文本质量有限，存在重复；
6. 去 AI 味 prompt 只是一种特定策略，其他策略可能得到不同结果；
7. 3-gram Jaccard 只是粗略的保真度指标，不能替代语义相似度或人工评估；
8. “AI 概率”不是“作弊概率”。

## 10 结论

本项目完成了从数据抽样、Qwen 生成与改写、开源检测器评估、水印实验到教师端研判流程的完整实验。结论是：

1. 开源中文检测器在域内样本上表现较强，但存在阈值饱和、跨模型漏报和水印误报；
2. “去 AI 味”改写没有稳定降低检出率，检测与规避是持续对抗；
3. 水印会被改写显著削弱，但不能单独作为证据；
4. 教师端应采用多源证据、人工研判和申诉机制，不能仅凭检测结果认定作弊；
5. “去 AI 味”工具应被限制在研究、教育和防御性评估范围内。

## 个人反思

我一开始以为把句子改得更口语化、更“像人”就能明显降低 AI 概率，但实验结果是：Hello-SimpleAI 只下降了 10 个百分点，Mokawa-AIGC 甚至更高。检查样本后我发现，Qwen 改写虽然换了词、变了句长，但整体仍然很“工整”，而且我用的去 AI 味 prompt 本身也带来了一些固定套路。另一方面，水印实验里改写确实把 z-score 从 8.23 拉到了 2.67，但未加水印文本也有 30% 被误判，这让我更直观地理解了“检测结果只能作为线索”。

如果继续做，我会扩大样本，加入非母语写作、正式公文、技术文档等“硬负例”，并尝试多个模型和多种改写策略；同时把教师端流程做成可操作的检查表，而不是只停留在流程图。

## 参考文献

1. Guo, B., Zhang, X., Wang, Z., Jiang, M., Nie, J., Ding, Y., Yue, J., & Wu, Y. (2023). How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection. arXiv:2301.07597.
2. Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., & Goldstein, T. (2023). A Watermark for Large Language Models. arXiv:2301.10226.
3. Krishna, K., Song, Y., Karpinska, M., Wieting, J., & Iyyer, M. (2023). Paraphrasing Evades Detectors of AI-Generated Text, but Retrieval is an Effective Defense. arXiv:2303.13408.
4. Sadasivan, V. S., Kumar, A., Balasubramanian, S., Wang, W., & Feizi, S. (2023). Can AI-Generated Text be Reliably Detected? arXiv:2303.11156.
5. Liang, W., Yuksekgonul, M., Mao, Y., Wu, E., & Zou, J. (2023). GPT detectors are biased against non-native English writers. Patterns, 4(7), 100779.
6. Hello-SimpleAI. ChatGPT Detector (Chinese). https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta-chinese
7. Mokawa3018. CMJ Chinese AIGC Text Detector (Apache-2.0). https://huggingface.co/mokawa3018/cmj-chinese-aigc-text-detector
8. Hello-SimpleAI. HC3-Chinese Dataset (CC-BY-SA-4.0). https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese
9. Qwen Team. Qwen2.5 Technical Report. https://arxiv.org/abs/2412.15115
10. Ollama. https://ollama.com/
11. Hugging Face Transformers. Watermarking utilities. https://huggingface.co/docs/transformers
12. Google DeepMind. SynthID Text. https://deepmind.google/science/synthid/
13. NIST. AI Risk Management Framework (AI RMF 1.0). https://www.nist.gov/itl/ai-risk-management-framework

## 附录：复现命令

```powershell
pip install -r requirements.txt
python src/download_models.py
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
