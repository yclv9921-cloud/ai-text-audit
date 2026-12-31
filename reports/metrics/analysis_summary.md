# 自动统计摘要

## 检测器指标（human vs AI）
| method      | scope                |   n |   accuracy |   precision |   recall |     f1 |    auc |
|:------------|:---------------------|----:|-----------:|------------:|---------:|-------:|-------:|
| hellosimple | human_vs_all_ai      | 100 |      0.96  |      1      |   0.95   | 0.9744 | 0.9987 |
| hellosimple | human_vs_qwen_family |  80 |      0.95  |      1      |   0.9333 | 0.9655 | 0.9983 |
| hellosimple | human_vs_chatgpt     |  40 |      1     |      1      |   1      | 1      | 1      |
| mokawa      | human_vs_all_ai      | 100 |      0.95  |      0.987  |   0.95   | 0.9682 | 0.9969 |
| mokawa      | human_vs_qwen_family |  80 |      0.975 |      0.9833 |   0.9833 | 0.9833 | 0.9992 |
| mokawa      | human_vs_chatgpt     |  40 |      0.9   |      0.9444 |   0.85   | 0.8947 | 0.99   |

## 各组检出率
| method      | group           |   n |   mean_ai_probability |   median_ai_probability |   detection_rate |
|:------------|:----------------|----:|----------------------:|------------------------:|-----------------:|
| hellosimple | chatgpt         |  20 |                0.9999 |                  0.9999 |             1    |
| hellosimple | human           |  20 |                0.0001 |                  0      |             0    |
| hellosimple | qwen            |  20 |                0.997  |                  0.9999 |             1    |
| hellosimple | qwen_deai       |  20 |                0.9039 |                  0.9999 |             0.9  |
| hellosimple | qwen_paraphrase |  20 |                0.899  |                  0.9999 |             0.9  |
| mokawa      | chatgpt         |  20 |                0.8726 |                  0.9981 |             0.85 |
| mokawa      | human           |  20 |                0.0457 |                  0.0063 |             0.05 |
| mokawa      | qwen            |  20 |                0.9462 |                  0.9997 |             0.95 |
| mokawa      | qwen_deai       |  20 |                0.9909 |                  0.9997 |             1    |
| mokawa      | qwen_paraphrase |  20 |                0.9922 |                  0.9997 |             1    |

## 规避效果
| method      |   original_detection_rate | rewritten_group   |   rewritten_detection_rate |   absolute_reduction |   relative_reduction |
|:------------|--------------------------:|:------------------|---------------------------:|---------------------:|---------------------:|
| hellosimple |                      1    | qwen_paraphrase   |                        0.9 |                 0.1  |               0.1    |
| hellosimple |                      1    | qwen_deai         |                        0.9 |                 0.1  |               0.1    |
| mokawa      |                      0.95 | qwen_paraphrase   |                        1   |                -0.05 |              -0.0526 |
| mokawa      |                      0.95 | qwen_deai         |                        1   |                -0.05 |              -0.0526 |