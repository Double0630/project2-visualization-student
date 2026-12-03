# Project 2 — Iris 分类器可视化

本项目使用 Matplotlib 展示 Iris 数据集上分类器的预测区域、类别概率和三维决策几何。数据加载、模型拟合、全部绘图函数、任务调度和指标导出均集中在 `main.py`，不依赖其他 Python 文件。

## 仓库地址

```text
https://github.com/Double0630/project2-visualization-student
```

提交前必须把 `Double0630` 替换为实际 GitHub 用户名，并确认仓库已对助教和老师开放。

## 项目结构

```text
project2-visualization-student/
├── main.py                         # 单文件实现：拟合、绘图、Task 4、指标导出
├── requirements.txt                # Python 依赖
├── data/
│   ├── learning_states.npz         # Task 4：301 组保存的权重和偏置
│   └── learning_history.csv        # Task 4：301 轮准确率历史
├── outputs/                        # 程序自动生成的图片和 metrics.json
├── report/
│   ├── overleaf/                   # Overleaf 可上传 LaTeX 项目
│   ├── project2_overleaf.zip       # 可直接上传 Overleaf 的压缩包
│   ├── 实验报告.md
│   └── 实验报告.docx
├── task-sources/                   # 课程提供的 Task 1–4 说明
└── README.md
```

`tasks.py` 是 starter 遗留文件，当前 `main.py` 不导入它，也不参与运行。

## 环境要求

推荐 Python 3.11。实际验证环境：

```text
Python       3.11
NumPy        2.4.6
Matplotlib   3.11.2
scikit-learn 1.9.1
Pillow       12.3.0
```

## 安装与运行

```powershell
git clone https://github.com/Double0630/project2-visualization-student.git
cd project2-visualization-student
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py --completed
```

`--completed` 会在仍有未实现绘图函数时返回非零退出码，可用于提交前自检。

## 数据文件恢复与校验

仓库应包含：

```text
data/learning_states.npz
data/learning_history.csv
```

如果文件缺失，从课程提供的原始压缩包解压并复制整个 `data/` 目录。然后在 PowerShell 中校验：

```powershell
Get-FileHash data\learning_states.npz -Algorithm SHA256
Get-FileHash data\learning_history.csv -Algorithm SHA256
```

预期 SHA-256：

```text
learning_states.npz   A5D8D0A40C8813261AA8509E0365A679187E42B755329D8D0B9E859A0B4216AE
learning_history.csv CC151998DA235BF9F430C81BFAD79639DA05D923C960676A9F39D339B06B472E
```

所有图片都可以由程序重新生成，不需要手工恢复。

## 实验设置

- Iris 数据由 `sklearn.datasets.load_iris()` 直接加载。
- Task 1 使用花瓣长度 `x3` 和花瓣宽度 `x4`。
- 分层划分：105 条训练、45 条验证，`random_state=42`。
- `StandardScaler` 只在训练集拟合，再用于验证集和二维探针。
- 逻辑回归：`max_iter=500`。
- 随机森林：100 棵树，`random_state=42`。
- Task 2/3 使用除 setosa 外的 100 个样本，特征顺序为 `[sepal width x2, petal length x3, petal width x4]`，输入为厘米原值。
- Task 4 使用 `learning_states.npz` 的 301 组 `(W, b)`，输入为训练集 scaler 标准化后的 `[petal length, petal width]`。

## 数值结果

| 模型 | 正确数 | 验证准确率 | 容差 |
| --- | ---: | ---: | ---: |
| Logistic regression | 41 / 45 | 0.9111 | ±0.0001 |
| Random forest | 43 / 45 | 0.9556 | ±0.0001 |

共同错分样本索引为 77 和 106。逻辑回归还错分 133、134。二分类模型参数为：

```text
w = [-0.6068884868, 2.7949621562, 2.4374146968]
b = -15.9803581887
```

Task 3 使用 `9 × 13 × 9 = 1053` 个探针；`model.classes_ = [1, 2]`，所以 `predict_proba(...)[:, 1]` 对应 `P(virginica)`。

Task 4 在 epoch 0、15、100、300 的训练/验证准确率分别为：

```text
0:   26.7% / 26.7%
15:  70.5% / 68.9%
100: 96.2% / 93.3%
300: 97.1% / 91.1%
```

## 输出文件

```text
outputs/logistic_regions.png
outputs/logistic_probabilities.png
outputs/forest_regions.png
outputs/forest_probabilities.png
outputs/boundary_3d.png
outputs/probability_3d.png
outputs/learning_replay.png
outputs/metrics.json
```

## Overleaf 实验报告

上传：

```text
report/project2_overleaf.zip
```

或者在 Overleaf 中新建项目并上传 `report/overleaf/` 整个目录。编译时选择：

```text
Menu → Compiler → XeLaTeX
```

提交前在 `report/overleaf/main.tex` 中把 `Double0630` 替换为实际 GitHub 用户名。

## 说明

- 3D 概率探针是人工构造的模型输入，不是新增观测样本。
- 3D 二分类模型使用全部 100 个 versicolor/virginica 样本拟合，不能与 Task 1 的 45 条留出验证结果混用。
- 本作业不重建连续目标量，因此上次评语中的 `mean_abs` 指标不适用；当前数值证据使用分类准确率、模型参数和 301 轮准确率记录。
