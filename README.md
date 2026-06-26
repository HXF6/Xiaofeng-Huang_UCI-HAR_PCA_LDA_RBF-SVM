# Xiaofeng-Huang_UCI-HAR_PCA_LDA_RBF-SVM
本代码文件夹为机器学习课程报告《面向人体行为识别的判别行降维与SVM分类方法研究》的实验实现部分，主要包含数据可视化、特征分析、降维方法和分类模型训练等代码。实验基于 UCI HAR Dataset，首先对六类人体活动的样本分布、类别占比、典型特征密度分布、特征相关性以及 PCA 累计解释方差进行可视化分析；随后实现 PCA、PCA+LDA 等降维方案，并结合 RBF-SVM 等分类模型进行人体活动识别实验；最后通过混淆矩阵、二维/三维降维空间可视化以及指标增量曲线，对不同方法的分类效果和类别可分性进行对比分析。
实验中涉及的六类人体活动包括：

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

## 1. 目录结构

```text
代码
├── 分类模型
│   ├── PCA_RBF_SVM.py
│   ├── PCA_RBF_SVM_results.csv
│   ├── PCA_LDA_RBF_SVM.py
│   └── PCA_LDA_RBF_SVM_results.csv
│
└── 结果可视化
    ├── Nested_and_Distributuin.py
    ├── Feature_Density.py
    ├── Interval_Counts.py
    ├── PCA_Explained_Var.py
    ├── PCA_Space.py
    ├── PCA_LDA_Space.py
    ├── Improvement_Area.py
    └── figures
        ├── 数据集类别分布图.png
        ├── 数据集类别占比图.png
        ├── 典型特征分布图1.png
        ├── 典型特征分布图2.png
        ├── 特征对相关系数分布图.png
        ├── PCA累计解释方差.png
        ├── PCA可视化_2D.png
        ├── PCA可视化_3D.png
        ├── PCA_LDA可视化_2D.png
        ├── PCA_LDA可视化_3D.png
        ├── Improvement_Accuracy.png
        ├── Improvement_Precision.png
        ├── Improvement_Recall.png
        └── Improvement_F1_score.png
```

## 2. 数据集说明

本实验使用 UCI HAR Dataset。数据集由智能手机内置的加速度计和陀螺仪采集得到，目标是根据传感器统计特征识别人体活动类别。

代码默认的数据集路径为：

```text
../../UCI HAR Dataset
```

因此，若从 `分类模型` 或 `结果可视化` 文件夹中的脚本运行程序，建议保持如下目录关系：

```text
UCI-HAR_PCA-LDA-RBF-SVM
├── UCI HAR Dataset
└── 代码
    ├── 分类模型
    └── 结果可视化
```

其中，`UCI HAR Dataset` 文件夹应包含原始数据集中的 `train`、`test`、`features.txt`、`activity_labels.txt` 等文件。

## 3. 分类模型代码

### 3.1 PCA_RBF_SVM.py

该脚本实现 PCA 降维后结合 RBF-SVM 分类器的人体活动识别实验。主要流程包括：

1. 读取 UCI HAR Dataset 的训练集和测试集；
2. 使用 `StandardScaler` 对 561 维特征进行标准化；
3. 对标准化后的特征进行 PCA 降维；
4. 基于降维结果训练 RBF-SVM 分类器；
5. 在测试集上计算分类性能指标。

输出指标包括：

- Accuracy
- Precision
- Recall
- F1-score

对应结果文件：

```text
分类模型/PCA_RBF_SVM_results.csv
```

### 3.2 PCA_LDA_RBF_SVM.py

该脚本实现 PCA + LDA 降维后结合 RBF-SVM 分类器的人体活动识别实验。主要流程包括：

1. 读取训练集和测试集；
2. 对原始 561 维特征进行标准化；
3. 使用 PCA 将特征降维至指定维度；
4. 在 PCA 结果基础上使用 LDA 进一步增强类别可分性；
5. 使用 RBF-SVM 完成分类训练与测试；
6. 输出不同 PCA 维度下的分类评价指标。

该方案用于验证：相比单独使用 PCA，加入 LDA 后可以进一步利用类别标签信息，使降维空间中的不同活动类别更加可分，从而提升分类模型的整体表现。

对应结果文件：

```text
分类模型/PCA_LDA_RBF_SVM_results.csv
```

## 4. 结果可视化代码

### 4.1 Nested_and_Distributuin.py

该脚本用于绘制数据集中六类人体活动的样本分布和类别占比图。

生成图片：

```text
结果可视化/figures/数据集类别分布图.png
结果可视化/figures/数据集类别占比图.png
```

其中，类别分布图用于观察六类活动样本数量是否均衡；类别占比图采用内外层结构展示静态活动、动态活动以及具体活动类别之间的比例关系。

### 4.2 Feature_Density.py

该脚本用于绘制典型特征的取值密度分布图。实验中选取了具有代表性的统计特征，例如：

- `tBodyAccMag-mean()`
- `tBodyAcc-sma()`

这些特征可以体现静态活动与动态活动在统计分布上的差异，有助于说明不同人体活动类别在原始特征空间中具有可区分的模式。

生成图片：

```text
结果可视化/figures/典型特征分布图1.png
结果可视化/figures/典型特征分布图2.png
```

### 4.3 Interval_Counts.py

该脚本用于统计特征对之间相关系数所在区间的数量，并绘制相关系数区间统计柱状图。

该图用于说明 UCI HAR Dataset 的 561 维特征中存在一定程度的相关性和冗余性，从而为后续使用 PCA、LDA 等降维方法提供依据。

生成图片：

```text
结果可视化/figures/特征对相关系数分布图.png
```

### 4.4 PCA_Explained_Var.py

该脚本用于绘制 PCA 累计解释方差曲线，展示随着主成分数量增加，累计解释方差贡献率的变化情况。

该图用于分析在保留主要信息的前提下，可以将原始 561 维特征压缩到较低维度，从而降低模型训练复杂度并减少特征冗余。

生成图片：

```text
结果可视化/figures/PCA累计解释方差.png
```

### 4.5 PCA_Space.py

该脚本用于绘制 PCA 降维后的二维和三维空间可视化结果。脚本将测试集样本投影到 PCA 空间中，并使用不同颜色区分六类人体活动。

生成图片：

```text
结果可视化/figures/PCA可视化_2D.png
结果可视化/figures/PCA可视化_3D.png
```

该图用于观察仅使用 PCA 降维时，不同类别样本在低维空间中的分布情况。

### 4.6 PCA_LDA_Space.py

该脚本用于绘制 PCA + LDA 降维后的二维和三维空间可视化结果。实验流程为：

```text
标准化 -> PCA-300 -> LDA-5 -> 可视化
```

生成图片：

```text
结果可视化/figures/PCA_LDA可视化_2D.png
结果可视化/figures/PCA_LDA可视化_3D.png
```

该图用于与 PCA 空间可视化结果进行对比，说明加入 LDA 后，不同活动类别在低维判别空间中的分离程度更加明显。

### 4.7 Improvement_Area.py

该脚本用于绘制 PCA + LDA + RBF-SVM 相较于 PCA + RBF-SVM 的分类性能增量图。脚本分别针对四个评价指标绘制改进前曲线、改进后曲线以及二者之间的增量阴影区域。

生成图片：

```text
结果可视化/figures/Improvement_Accuracy.png
结果可视化/figures/Improvement_Precision.png
结果可视化/figures/Improvement_Recall.png
结果可视化/figures/Improvement_F1_score.png
```

该组图用于直观展示 PCA + LDA 方案在不同 PCA 维度下对 RBF-SVM 分类性能的提升效果。

## 5. 运行环境

建议使用 Python 3.9 及以上版本运行代码。主要依赖库包括：

```text
numpy
pandas
matplotlib
scikit-learn
```

如需安装依赖，可执行：

```bash
pip install numpy pandas matplotlib scikit-learn
```

## 6. 运行方式

进入对应脚本所在目录后，直接使用 Python 运行即可。例如：

```bash
cd 代码/分类模型
python PCA_RBF_SVM.py
python PCA_LDA_RBF_SVM.py
```

或运行可视化脚本：

```bash
cd 代码/结果可视化
python Nested_and_Distributuin.py
python Feature_Density.py
python Interval_Counts.py
python PCA_Explained_Var.py
python PCA_Space.py
python PCA_LDA_Space.py
python Improvement_Area.py
```

运行后，分类模型结果会保存为 CSV 文件，可视化结果会保存到：

```text
代码/结果可视化/figures
```

## 7. 实验结果概述

本实验首先对 UCI HAR Dataset 的类别分布和特征分布进行分析，结果表明六类人体活动样本整体较为均衡，且部分统计特征在静态活动和动态活动之间存在明显差异。

随后，通过相关系数统计和 PCA 累计解释方差曲线可以观察到，原始 561 维特征中存在一定冗余，使用降维方法具有必要性。

在分类实验中，PCA + RBF-SVM 可以取得较好的识别效果；进一步引入 LDA 后，模型能够利用类别标签信息增强类间可分性。实验结果表明，PCA-300 + LDA-5 + RBF-SVM 在测试集上取得了更优的分类性能，说明 PCA 与 LDA 结合能够在降低特征维度的同时提升人体活动识别效果。

## 8. 注意事项

1. 请确保 `UCI HAR Dataset` 文件夹与 `代码` 文件夹处于同一级报告目录下。
2. 若运行脚本时出现路径错误，请检查脚本中的 `../../UCI HAR Dataset` 是否与本地目录结构一致。
3. 若绘图时中文无法正常显示，请确认系统中已安装宋体；若英文或数字字体显示异常，请确认系统中已安装 Times New Roman。
4. `figures` 文件夹用于保存所有绘图结果，重新运行脚本可能覆盖已有图片。
