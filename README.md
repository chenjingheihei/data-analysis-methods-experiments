# 数据分析方法四次实验报告代码仓库

本仓库整理了《数据分析方法》课程四次实验的核心代码、结果与报告，供课程期末报告与代码展示使用。

## 目录结构

- `exp1_titanic_logistic_regression/`：Titanic 数据清洗、特征工程、逻辑回归与 BGD/SGD/mini-batch GD 实现。
- `exp2_titanic_knn_neural_net/`：Titanic 的 KNN（k=3/5/7/11）与手写神经网络（四种学习率）实验。
- `exp3_longtail_image_classification/`：32×32 RGB 图像、10 类长尾分布下的迁移学习、类别平衡线性探针与多骨干概率融合。
- `exp4_oil_temperature_forecasting/`：168×6 调度计划输入预测未来 96 小时变压器油温的 GRU 模型、微调与集成。
- `report/`：最终四次实验报告（DOCX 与 PDF）。
- `requirements.txt`、`.gitignore`：环境依赖与忽略规则。

## 运行说明

1. 安装依赖：`pip install -r requirements.txt`。
2. `exp1` 与 `exp2` 的脚本中保留了原始实验环境的绝对路径（如 `D:\...`）；运行前请按 `data/` 目录修改路径。`exp2` 的教师测试集标签文件未放入仓库，运行评分部分前请按课程要求放置。
3. `exp3` 的数据、结果与原始报告已放入对应目录；代码中部分绝对路径请按本仓库目录调整。
4. `exp4` 的训练数据体积较大，未随仓库上传；运行前请将 `train_x.npy`、`train_y.npy`、`test_x.npy` 放入对应 `data/` 目录，并把脚本中的 `DATA` 路径改为该目录。
5. 最终报告见 `report/`；GitHub 仓库：https://github.com/chenjingheihei/data-analysis-methods-experiments（Public）。

## 实验数据与结果摘要

| 实验 | 核心方法 | 主要结果 |
|---|---|---|
| 实验一 Titanic 逻辑回归 | 污染数据清洗 + 工程特征 + L2 逻辑回归 + BGD/SGD/mini-batch | 5×5 重复分层 CV 82.38%；三次提交最高测试准确率 82.06% |
| 实验二 Titanic KNN 与神经网络 | 15 维特征；KNN k=3/5/7/11；手写 15-16-8-1 MLP 四种学习率 | KNN k=7 测试 80.49%；ANN lr=0.01 测试 81.61% |
| 实验三 长尾图像分类 | ImageNet 预训练特征 + 类别平衡线性探针 + 多骨干概率融合 | 25 折 Macro-F1 0.5668；OOF Macro-F1 0.5744，准确率 75.1% |
| 实验四 油温时序预测 | 168×6 输入 + 2 层 GRU + L2 微调 + 多随机种子集成 | 20% 留出集 MAE 0.6543（集成），Ridge 1.8470 |
