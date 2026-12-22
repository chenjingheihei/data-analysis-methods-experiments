# 实验二：Titanic 的 KNN 与神经网络

- 任务：在同一个 Titanic 数据上实现 KNN（k=3/5/7/11）与手写神经网络（15-16-8-1）。
- 特征：15 维（数值特征 z-score、类别特征 one-hot，甲板归并为 ABC/DE/FG/U）。
- KNN：欧氏距离矩阵 + argpartition，k=3/5/7/11，测试准确率最高为 k=7 的 80.49%。
- 神经网络：ReLU 隐层、Sigmoid 输出、BCE、He 初始化、mini-batch SGD（batch=32，300 epoch），比较四种学习率。
- 结果：ANN 在 lr=0.01 时测试准确率 81.61%、AUC 0.8544；KNN k=7 测试准确率 80.49%、AUC 0.8271。
- 说明：教师提供的测试集真值文件未放入公开仓库；运行评分部分前请按课程要求放置到 `data/`。
