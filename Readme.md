# Name That LLM

## 背景

[Name That LLM](https://www.kaggle.com/competitions/name-that-llm) 要求根据一段文本，在 18 个候选语言模型中判断其来源。训练集包含 2,699 段带标签文本，按 150 个 prompt 组织；评分指标是 Balanced Accuracy，即 18 个类别召回率的平均值。

## 研究方法

研究从 CPU 文本基线开始，逐步测试传统特征、冻结编码器、冻结生成式模型、模型融合等。

| 分支 | 实现方式 | 结果 | 结论 |
|---|:--|:---|:--|
| CPU 文本分类 | 词/字符 TF-IDF、风格特征、四视角特征 + 线性 SVM | 最佳固定五折 OOF **0.3756**；Kaggle Public **0.372** | 整个研究的基线 |
| 冻结 BGE-small 编码器 | CLS/掩码均值池化 + 分类器 | 各配置 OOF **0.1515** | 未优于过 CPU 基线，从而未选用 |
| 冻结 Qwen3-1.7B | 比较 4 种层/池化视角及线性、RBF 分类头 | 最佳 grouped OOF **0.3512** | 单独使用不如 CPU；错误有互补性 |
| CPU + Qwen3-1.7B 固定排名融合 | CPU 与 Qwen 各自产生 18 类分数，等权合并排名 | 原有 OOF **0.4093**；<br/>Kaggle Public **0.417** | 当前最佳且已提交方案 |
| 冻结 Qwen3-8B<br />/CPU+Qwen3-8B固定排名融合 | 中间层特征 + 线性 SVM，再与 CPU 融合 | 最佳 grouped OOF **0.3512**；<br/>CPU 融合 OOF **0.4071** | 效果未超过 1.7B 融合；未替换当前方案 |

对每个样本，两个分类器各自产生一组 18 类决策分数；两组分数分别转换成类别排名，然后将对应类别排名等权相加，排名总和最低的类别获选。若总排名并列，则用 CPU 分类器分数打破平局。类别顺序会显式对齐。融合权重和规则固定，没有在验证标签上拟合权重、阈值或校准参数。

验证按 `prompt_id` 固定分成五折，确保同一提示词不同时出现在训练折和验证折；每折内独立拟合需要学习的特征变换与分类器。该设计用于减少模型记住 prompt 内容造成的验证泄漏。

## 实验结果

| 实验方法              | Kaggle公共榜 | 按prompt_id固定分成五折 OOF |
| :-------------------- | :----------- | :-------------------------- |
| CPU                   | 0.372        | 0.3756                      |
| 冻结 BGE-small 编码器 | /            | 0.1515                      |
| 冻结 Qwen3-1.7B       | /            | 0.3512                      |
| CPU + Qwen3-1.7B      | **0.417**    | 0.4093                      |
| 冻结 Qwen3-8B         | /            | 0.3512                      |
| CPU + Qwen3-8B        | /            | 0.4071                      |

在原有配对 OOF 预测中，Qwen 分支正确识别了 CPU 分支误分类的部分样本，表明两分支的预测结果具有互补性。融合 OOF 基于参与过模型选择的固定折，因此可能存在模型选择导致的乐观偏差。0.417为在Kaggle公共榜取得的成绩。

## 复现方式

1. 从本仓库获取最终版本的Notebook，并在 Kaggle Notebook 编辑器中通过 **File → Import Notebook** 导入，其中包含完整源代码。
2. 通过 **Add Input** 挂载 **Name That LLM 官方比赛数据**和官方 **Qwen3-1.7B-Base（Transformers，Version 1）**模型。确认比赛数据中的 `train.csv` 和 `test.csv` 已出现。
3. 选择**GPU T4 × 2，关闭 Internet**，点击 **Run All**。Notebook 会执行固定五折验证，训练 CPU 分类器和 Qwen 特征分类头，再用全部标注数据拟合并融合两个分类器。
4. 等待 Notebook 在官方文本集上重新训练各分类分支，确认显示成功信息，并最终生成 `/kaggle/working/submission.parquet`。当前交互预览只有少量测试行；正式提交时 Kaggle 会用隐藏测试集重新运行 Notebook。
5. 选择 **Save Version → Save & Run All**，等待版本运行完成。在该版本的 **Output** 中选择 `submission.parquet`，提交该版本的Notebook，等待Kaggle重新运行并进行评分。
