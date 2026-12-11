# 猫狗图像分类：从零 CNN 与迁移学习

一个完整的深度学习课程项目：用 PyTorch 在 Kaggle *Dogs vs. Cats* 上做二分类（cat / dog），包含**从零搭建的 CNN**、**ResNet18 两阶段迁移学习**、以及**四组控制变量的对比实验**，并附带从"前置学习"到"代码精讲""答辩速记"的全套中文文档。

**主结果：ResNet18 两阶段迁移学习，测试集准确率 98.72% ± 0.18%（3 个随机种子，测试集 2500 张）。**

![四组对比实验测试准确率](5.项目使用指南/figures/fig_all_experiments.png)

---

## 这个项目做了什么

| 部分 | 内容 |
|---|---|
| 数据 | Kaggle *Dogs vs. Cats*：训练 22500 张（猫狗各 11250）、测试 2500 张（各 1250），统一 224×224 + ImageNet 归一化，训练集使用数据增强 |
| 路线一：自搭 CNN | 7 个卷积层 / 4 个池化层 / 3 个全连接层，含 BatchNorm 与 Dropout，约 0.85M 参数 |
| 路线二：迁移学习 | ResNet18（ImageNet 预训练）→ 阶段 A 冻结 backbone 只训分类头 → 阶段 B 解冻 `layer4` 用小学习率微调 |
| 四组实验 | E1 数据增强开/关、E2 自搭 vs 迁移、E6 冻结 vs 微调、E7 轻量化（GAP vs Flatten + 大 FC） |
| 评估产出 | 准确率、损失/准确率曲线、混淆矩阵、高置信度错误样本网格 |
| 复现性 | 所有随机源固定种子（42/43/44）；90:10 划分用固定 `split_seed=42`；每个 run 落盘配置与逐 epoch 历史 |

## 结果一览

| 实验 | 配置 | 参数量 | 测试准确率（mean ± std，3 seeds） |
|---|---|---|---|
| E1 | 无增强 / 有增强 | 0.848M | 88.16% ± 8.04% / **91.67% ± 0.53%** |
| E2 | 自搭 CNN / ResNet18 迁移 | 0.848M / 11.178M | 91.67% ± 0.53% / **98.72% ± 0.18%** |
| E6 | 仅训分类头 / 解冻 layer4 微调 | 11.178M | 97.81% ± 0.38% / **98.72% ± 0.18%** |
| E7 | GAP / Flatten + 大 FC | 0.848M / 26.407M | **91.67% ± 0.53%** / 90.76% ± 4.68% |

三个结论：

1. **迁移学习是主结果**：比自搭 CNN 高 7.05 个点，训练时间还少约 2/3；
2. **微调确实有效**：仅训分类头已到 97.81%，解冻 `layer4` 后 98.72%（+0.91），且波动更小；
3. **数据增强买到的是稳定性**：均值 +3.51 个点主要来自 `seed=43` 的一次崩盘，标准差从 8.04% 压到 0.53%；
   轻量化同理——GAP 与大 FC 精度不可区分，但参数少约 31 倍、方差小约 78 倍。

![参数量与精度](5.项目使用指南/figures/fig_params_vs_acc.png)

详细的逐 seed 拆解、混淆矩阵、错误样本类型分析见 [项目报告](5.项目使用指南/PROJECT_REPORT.md)。

## 仓库结构

文档按 **1–5** 编号组织，代码放在第 3 章目录里：

```
.
├─ README.md                          ← 你正在看的文件：项目是什么 / 结构 / 怎么跑 / 结果
│
├─ 1.前置学习/                        进项目前要补的三份材料
│  ├─ 00-前置学习导读.md              本章怎么用、与项目代码的对应关系、自检清单
│  ├─ 01-Part7-加载图像数据-精讲.md    ImageFolder / transforms / DataLoader 逐 Cell 精讲
│  ├─ 02-Part8-迁移学习-精讲.md        冻结、换头、微调两阶段逐 Cell 精讲
│  ├─ 03-cifar10-CNN-精讲.md          从零搭 CNN 的逐 Cell 精讲
│  └─ *.ipynb                        三份原始 notebook
│
├─ 2.项目要求及方案/
│  ├─ 04-项目实现方案.md              评分标准 → 方案章节对照、数据清点、实验设计
│  └─ 深度学习基础课程猫狗识别项目说明与评分标准.docx
│
├─ 3.项目实现/                        ★ 唯一可运行的代码
│  ├─ README.md                       本章说明：模块职责、运行顺序、产物
│  ├─ check_data.py                   数据体检
│  ├─ prepare_cache.py                一次性生成 256×256 uint8 缓存
│  ├─ run_experiments.py              15 个 run 的统一入口
│  ├─ summarize.py                    汇总成表与对比图
│  ├─ 一键复现.py                     不带参数的完整流程
│  ├─ requirements.txt
│  └─ src/                            data / models / engine / runner / plots
│
├─ 4.代码精讲/                        11 篇逐文件讲解（05–15）
│  ├─ 05-代码讲解-00-整体.md           一条 jpg 怎么变成 98.72%
│  ├─ 06 … 15                         按文件逐篇拆解
│
└─ 5.项目使用指南/
   ├─ PROJECT_REPORT.md               项目报告（数据、实现、实验、结果、错误分析）
   ├─ 16-换机器运行指南.md             换台电脑要改哪几行
   ├─ 17-答辩问答速记.md               答辩可能被问的问题与答法
   └─ figures/                        由报告汇总表重绘的对比图
```

## 怎么跑起来

### 1. 环境

Python 3.10 + PyTorch 2.7.1 + torchvision 0.22.1（CUDA 11.8 版；纯 CPU 也能跑）。

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r 3.项目实现/requirements.txt
```

### 2. 准备数据

数据集**不在仓库里**，需要自己放到本地，并保持 `ImageFolder` 约定的目录结构：

```
Cat_Dog_data/
├─ train/cat/*.jpg   (11250)
├─ train/dog/*.jpg   (11250)
└─ test/cat/*.jpg    (1250)
   test/dog/*.jpg    (1250)
```

数据路径写在几个脚本的常量里（`prepare_cache.py` 的 `DATA_ROOT` 没有命令行参数，必须手改），改动清单见 [换机器运行指南](5.项目使用指南/16-换机器运行指南.md)。

### 3. 跑实验

```bash
cd 3.项目实现

# 数据体检（约 3–5 分钟）
python check_data.py "d:\DeepStudy\Project1\Cat_Dog_data"

# 生成 256×256 缓存，只跑一次，约 4.4GB
python prepare_cache.py

# 冒烟测试：每个 run 只跑 1 epoch / 3 个 batch，先确认链路通
python run_experiments.py --smoke

# 正式实验：复现报告里的两条命令
python run_experiments.py --only transfer --seeds 42 43 44 --force
python run_experiments.py --only e1 e7 --seeds 42 43 44 --force \
       --epochs-cnn 12 --epochs-heavy 12 --batch-size 48

# 汇总成表和图
python summarize.py
```

不想敲命令可以运行 `一键复现.py`，它会按顺序执行上述步骤，并按 seed 跳过已完成的部分。

### 4. 产物在哪

所有产物写到**仓库根目录的 `outputs/`**（未提交到 Git，需要本地生成）：

```
outputs/
├─ results/<run_id>/    config / history / best.pt / curves.png / test_cm.png / test_errors.png ...
└─ summary/             runs.csv、experiment_summary.csv/.md、fig_E1/E2/E6/E7.png
```

原作者实测（RTX 4070 Laptop 8GB）：迁移学习 6 个 run 共 12.8 分钟；自搭 CNN 9 个 run 共 64.2 分钟；E7 大 FC 的 12 epoch 重跑额外 24.6 分钟。全部训练约 1.7 小时（不含一次性缓存预处理 5.5 分钟）。

## 文档导航

| 章节 | 从这里读 |
|---|---|
| 1. 前置学习 | [00-前置学习导读](1.前置学习/00-前置学习导读.md) → [Part 7 数据管道](1.前置学习/01-Part7-加载图像数据-精讲.md) → [cifar10 CNN](1.前置学习/03-cifar10-CNN-精讲.md) → [Part 8 迁移学习](1.前置学习/02-Part8-迁移学习-精讲.md) |
| 2. 项目要求及方案 | [04-项目实现方案](2.项目要求及方案/04-项目实现方案.md) |
| 3. 项目实现 | [3.项目实现/README.md](3.项目实现/README.md)（代码见同目录） |
| 4. 代码精讲 | [05-整体](4.代码精讲/05-代码讲解-00-整体.md) → 06…15 逐文件 |
| 5. 项目使用指南 | [项目报告](5.项目使用指南/PROJECT_REPORT.md)、[换机器运行](5.项目使用指南/16-换机器运行指南.md)、[答辩速记](5.项目使用指南/17-答辩问答速记.md) |

## 仓库里没有的东西

| 内容 | 原因 | 怎么得到 |
|---|---|---|
| 数据集 `Cat_Dog_data/` | 课程提供，体积大且不便再分发 | 按上文目录约定放本地 |
| `outputs/` 训练产物 | 权重与图片体积大，属于运行结果 | 跑一遍第 5 节的命令即可生成 |
| `3.项目实现/cache/` 缓存 | 约 4.4GB | `python prepare_cache.py` |
| 原始 notebook 的 `assets/` 图片 | 原课程素材未随仓库提供 | 不影响阅读：01–03 的精讲已用文字复述 |

## 引用与来源

- 数据集：Kaggle *Dogs vs. Cats*（课程提供，22500 训练 / 2500 测试）
- 预训练权重：`torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`，来源 PyTorch torchvision 官方模型库
- 数据管道写法参考课程 Notebook Part 7；迁移学习两阶段写法参考 Part 8；自搭 CNN 结构参考 `cifar10_cnn_solution.ipynb` 并针对 224×224 输入重新设计
- 除上述参考外，模型、训练、评估、实验编排代码均为本项目自行实现
