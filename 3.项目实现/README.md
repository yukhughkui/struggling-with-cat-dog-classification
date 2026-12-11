# 第 3 章 · 项目实现（可运行代码）

> 本目录是**整个仓库唯一可运行的代码**。第 1、2 章是准备与方案，第 4 章是逐文件讲解，第 5 章是使用与答辩；真正跑实验只需要这个目录。
>
> 主结果：ResNet18 两阶段迁移学习，测试准确率 **98.72% ± 0.18%**（3 seeds，测试集 2500 张），详见 [项目报告](../5.项目使用指南/PROJECT_REPORT.md)。

---

## 一、目录结构

```
3.项目实现/
├─ check_data.py          数据体检：数量 / 类别 / 尺寸 / 损坏文件
├─ prepare_cache.py       一次性把 25000 张图解码成 256×256 uint8 缓存
├─ run_experiments.py     四组实验（15 个 run）的统一入口
├─ summarize.py           汇总 runs → CSV / Markdown / 对比图
├─ 一键复现.py             不带参数的完整流程（检查 → 缓存 → 训练 → 汇总）
├─ requirements.txt
├─ src/
│  ├─ data.py             数据管道：缓存读取、90:10 划分、两套 transforms
│  ├─ models.py           自搭 CNN（GAP / 大 FC）+ ResNet18 迁移
│  ├─ engine.py           一个 epoch 的训练/验证、AMP、早停、落盘
│  ├─ runner.py           单 run 编排 + 最终测试集评估
│  └─ plots.py            曲线 / 混淆矩阵 / 错误样本三张图
└─ cache/                 运行 prepare_cache.py 后生成，约 4.4GB（不入库）
```

## 二、每个文件管什么

| 文件 | 职责 | 什么时候用 |
|---|---|---|
| `check_data.py` | 按 `ImageFolder` 约定核对 `train/test × cat/dog` 的数量、可解码性、尺寸分布 | 拿到数据后第一步 |
| `prepare_cache.py` | 把图片批量解码、缩放、中心裁到 256×256，写成 `.npy` 内存映射 | 只需跑一次，之后训练不再解码 JPEG |
| `src/data.py` | 读缓存、按固定 `split_seed` 做 90:10 划分、构造训练增强与评估变换 | 被 `runner.py` 调用 |
| `src/models.py` | `build_custom_cnn(use_gap=...)`、`build_resnet18(freeze_backbone=...)`、`unfreeze_layer4()` | 被 `runner.py` 调用 |
| `src/engine.py` | `fit()` 训练循环、`evaluate()` 评估、`set_seed()`、`save_predictions()` | 被 `runner.py` 调用 |
| `src/runner.py` | `run_one()` 把数据+模型+优化器串起来并落盘；`evaluate_on_test()` 做最终测试 | 被 `run_experiments.py` 调用 |
| `src/plots.py` | 画训练曲线、混淆矩阵、高置信度错误样本 | 最终评估时调用 |
| `run_experiments.py` | `build_specs()` 生成 15 个 run 的配置，逐个调度，支持断点续跑 | 正式实验入口 |
| `summarize.py` | 扫描 `outputs/results/*`，汇总成均值±标准差表与对比图 | 全部跑完后 |
| `一键复现.py` | 依次调用上面几个脚本，按 seed 判断续跑，适合不想敲命令的场景 | 可选 |

模块之间的调用关系、以及"一个 run 是怎么被跑出来的"，见 [代码精讲 00 · 整体](../4.代码精讲/05-代码讲解-00-整体.md)。

## 三、环境

- Python 3.10，PyTorch 2.7.1 / torchvision 0.22.1（CUDA 11.8 版；纯 CPU 也能跑，只是慢）
- 原作者实测：Windows + RTX 4070 Laptop 8GB
- 安装：

```bash
# 先按显卡装对 torch（requirements.txt 里有完整说明）
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## 四、数据

数据集（Kaggle *Dogs vs. Cats*，课程提供）**不在本仓库内**，需要自己放到本地，并保持下面的目录约定（类别子目录名必须是 `cat` / `dog`）：

```
Cat_Dog_data/
├─ train/cat/*.jpg   (11250)
├─ train/dog/*.jpg   (11250)
└─ test/cat/*.jpg    (1250)
   test/dog/*.jpg    (1250)
```

验证集不单独建目录：训练时从 `train` 按 90:10 随机切，`split_seed=42` 固定。

数据路径可以通过命令行覆盖（推荐），也有两处写死的默认值需要改：

| 文件 | 位置 | 说明 |
|---|---|---|
| `run_experiments.py` | `DEFAULT_DATA`（第 26 行） | 可被 `--data-root` 覆盖 |
| `check_data.py` | `main()` 的默认参数 | 可被第一个位置参数覆盖 |
| `prepare_cache.py` | `DATA_ROOT`（第 26 行） | **没有命令行参数，必须手改** |
| `一键复现.py` | `DATA_ROOT`、`TORCH_ENV_PYTHON` | 拖不动就改这两个常量 |

逐条改法见 [换机器运行指南](../5.项目使用指南/16-换机器运行指南.md)。

## 五、跑起来：五步

```bash
# 1) 数据体检（约 3–5 分钟，逐张校验 25000 张图）
python check_data.py "d:\DeepStudy\Project1\Cat_Dog_data"

# 2) 生成 256×256 缓存（首次约 6 分钟，产出约 4.4GB，只跑一次）
python prepare_cache.py

# 3) 冒烟测试：每个 run 只跑 1 epoch、每轮 3 个 batch，确认链路通了
python run_experiments.py --smoke

# 4) 正式实验（复现报告里那两行命令）
python run_experiments.py --only transfer --seeds 42 43 44 --force
python run_experiments.py --only e1 e7 --seeds 42 43 44 --force \
       --epochs-cnn 12 --epochs-heavy 12 --batch-size 48

# 5) 汇总成表和图
python summarize.py
```

也可以直接运行 `一键复现.py`，它按上述顺序执行，并会跳过已完成的 seed。

### 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data-root` | `d:\DeepStudy\Project1\Cat_Dog_data` | 数据根目录 |
| `--out-root` | `<仓库根>/outputs` | 所有产物位置 |
| `--seeds` | `42 43 44` | 训练种子，报告用这 3 个 |
| `--only` | 全部 | `transfer` / `e1` / `e7`，可多选 |
| `--epochs-a` / `--epochs-b` | 6 / 8 | ResNet18 阶段 A / B |
| `--epochs-cnn` / `--epochs-heavy` | 20 / 12 | 自搭 CNN（GAP 版 / 大 FC 版） |
| `--batch-size` | 32 | 迁移学习用 32；E1/E7 的自搭 CNN 用 48 |
| `--num-workers` | 0 | Windows 下多进程加载反而更慢，保持 0 |
| `--smoke` | 关 | 冒烟测试 |
| `--force` | 关 | 已有结果也重跑 |
| `--skip-final-eval` | 关 | 跳过最终测试集评估 |

> E2（自搭 vs 迁移）和 E6（冻结 vs 微调）**不需要单独训练**：它们只是从已有的 `cnn_gap_aug_on_*` / `resnet_stageA_*` / `resnet_stageB_*` 里组合出来的对比，`summarize.py` 会自动生成。

## 六、一次完整的运行会产出什么

15 个 run 的名称与归属：

| 实验 | run_id |
|---|---|
| 迁移学习阶段 A | `resnet_stageA_s42` / `s43` / `s44` |
| 迁移学习阶段 B（E2、E6 的实验组） | `resnet_stageB_s42` / `s43` / `s44` |
| E1 有增强 | `cnn_gap_aug_on_s42` / `s43` / `s44` |
| E1 无增强 | `cnn_gap_aug_off_s42` / `s43` / `s44` |
| E7 大 FC | `cnn_heavy_aug_on_s42` / `s43` / `s44` |

产物写在**仓库根目录**的 `outputs/`（未提交到 Git，需要本地生成）：

```
outputs/
├─ results/<run_id>/
│  ├─ config.json          本次 run 的完整配置
│  ├─ history.csv/json     逐 epoch 的 loss / acc / 学习率 / 耗时
│  ├─ metrics.json         验证集最优准确率、参数量、训练时长、显存
│  ├─ model_structure.txt  模型结构打印
│  ├─ best.pt              验证集最优权重
│  ├─ val_preds.npz        验证集预测
│  ├─ curves.png           训练/验证曲线
│  ├─ test_preds.npz       测试集真实标签、预测、概率
│  ├─ test_cm.png          测试集混淆矩阵
│  ├─ test_errors.png      置信度最高的 15 张错图
│  └─ test_metrics.json    测试集准确率与 loss
└─ summary/
   ├─ runs.csv              逐 run 明细
   ├─ experiment_summary.csv / .md   均值 ± 标准差汇总
   └─ fig_E1/E2/E6/E7.png   四组对比图
```

## 七、实验定义与结果

| 编号 | 变量 | 对照组 | 实验组 |
|---|---|---|---|
| E1 | 是否使用数据增强 | `cnn_gap_aug_off` | `cnn_gap_aug_on` |
| E2 | 模型来源 | `cnn_gap_aug_on` | `resnet_stageB` |
| E6 | 是否解冻微调 | `resnet_stageA` | `resnet_stageB` |
| E7 | 分类头聚合方式 | `cnn_heavy`（Flatten + 大 FC） | `cnn_gap_aug_on`（GAP） |

控制变量：同一 90:10 划分（`split_seed=42`）、同一测试集、同一评估代码，每个配置 3 个训练种子。

| 实验 | 配置 | 参数量 | 测试准确率 |
|---|---|---|---|
| E1 | 无增强 / 有增强 | 0.848M | 88.16% ± 8.04% / **91.67% ± 0.53%** |
| E2 | 自搭 CNN / ResNet18 迁移 | 0.848M / 11.178M | 91.67% ± 0.53% / **98.72% ± 0.18%** |
| E6 | 仅训分类头 / 解冻 layer4 | 11.178M | 97.81% ± 0.38% / **98.72% ± 0.18%** |
| E7 | GAP / Flatten + 大 FC | 0.848M / 26.407M | **91.67% ± 0.53%** / 90.76% ± 4.68% |

完整分析（含逐 seed 拆解、混淆矩阵、错误样本类型）见 [项目报告](../5.项目使用指南/PROJECT_REPORT.md)。

## 八、复现性约定

- `set_seed(seed)` 同时固定 Python / NumPy / PyTorch / CUDA 的随机源；
- 划分索引由 `split_seed=42` 固定，不随训练种子变化，所以 E1/E2/E6/E7 之间可比；
- 每个 run 落盘 `config.json` 与逐 epoch 的 `history.csv`；
- 早停与最优权重只用验证集，测试集只在最后评估一次。

## 九、常见问题

| 现象 | 原因 / 处理 |
|---|---|
| 第一次 `import torch` 很慢（分钟级） | 本机冷启动问题，与代码无关；缓存 + `num_workers=0` 就是为了把这份成本只付一次 |
| 提示"未找到 256px 缓存" | 没跑 `prepare_cache.py`，会退化成逐张解码 JPEG，非常慢 |
| 图上中文变方块 | `src/plots.py` 用 `Microsoft YaHei`，Linux/macOS 需装中文字体或改字体名 |
| 显存不够 | 降 `--batch-size`；自搭 CNN 用 48 是原作者 8GB 显存下的选择 |
| 中途断了要重跑吗 | 不用，`run_experiments.py` 见 `metrics.json` 就跳过；`一键复现.py` 也按 seed 续跑 |

---

上一章：[第 2 章 项目要求及方案](../2.项目要求及方案/04-项目实现方案.md) ｜ 下一章：[第 4 章 代码精讲](../4.代码精讲/05-代码讲解-00-整体.md) ｜ 回到 [仓库首页](../README.md)
