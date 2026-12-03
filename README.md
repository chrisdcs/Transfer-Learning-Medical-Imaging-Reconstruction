# Transfer Learning for Medical Imaging Reconstruction

## 目录结构

```
run.py            训练入口：python run.py --list / python run.py <实验名>
utils/            模型、数据集、指标、checkpoint 存取（训练与评估共用）
training/         训练实验，一个实验一个文件，用 @register("名字") 注册
  experiments/train/     从头训练
  experiments/transfer/  加载预训练权重后在新域上微调
eval/             评估：evaluate.py 统一评估循环，experiments/ 下每个 notebook 对应一个脚本
results/          评估输出（csv + 逐切片 json），results/logs/ 放训练日志
figures/          论文图
notebooks/        原 notebook（未纳入 git），探索类的在 notebooks/archive/
trained_models/   所有 checkpoint（未纳入 git）
scripts/          预处理脚本（gen_init.py）
data/             数据 .mat（未纳入 git）
```

## 训练

```bash
python run.py --list                 # 列出已注册实验
python run.py ind                    # 跑一个实验（默认配置）
```

换配置直接调函数，例如：

```python
from training.experiments.transfer.lda import run_lda
run_lda(target='cardiac', ckpt_path='trained_models/lda/universal/checkpoints_5_sampling_cartesian/checkpoint.pth')
```

checkpoint 统一放在 `trained_models/<模型家族>/`：`lda`、`unet`、`humus_net`、`meta`、`umri`。

## 评估

每个评估脚本是一张按 notebook cell 顺序排的表（`ENTRIES`），一个命令跑完，结果写到
`results/<名字>.csv` 和 `results/<名字>_per_slice.json`：

```bash
python -m eval.experiments.universal              # 全部
python -m eval.experiments.universal --only knee  # 只跑名字含 knee 的条目
python -m eval.experiments.universal --limit 20   # 每条只评估前 20 个切片（快速检查）
```

checkpoint 缺失的条目标 `status=missing`，不中断。评估统一用 `model.eval()`，测试集不 shuffle，
笛卡尔 mask 固定随机种子。
