# 项目记忆（重构中）

> 本文件供远程 server 上的 agent 读取。包含服务器信息，请勿推送到公开仓库。

## 目标

把原先"脚本重复、命名混乱、靠注释切换配置"的训练代码重构成：

1. 模型类语义化命名
2. 配置显式化（不再靠注释/取消注释切换实验）
3. 训练循环去重，统一入口
4. 每个实验可独立运行、可对比

原则：每次只动一小步，旧脚本保留可运行，验证通过再合并。

## 分支

- 重构分支：`refactor/training-cleanup`
- 基线分支：`main`（原 commit `e59a3ce`）
- 首个重构提交：`05d3e02`

## 已完成

### 1. 基础设施

训练与评估共用的放 `utils/`，训练专属的放 `training/`：

- `utils/dataset.py`：旧 tuple 版函数（上半区，待删）+ 新 dict 版 Dataset（下半区）
  共 5 个：AnatomyDataset / UniversalDataset / UniversalSamplingDataset / InitDataset / SplitDataset
  + `collate_dict`。字段：`im_input, k_input, mask, img_gnd, k_gnd, tag`（Split 另有 im_v1/k_v1/mask_v1 等）。
  **修正了旧 `universal_data` 的 tag 循环 bug**：旧代码 `anatomy_names[idx % n_anatomy]`
  交错打标签，而数据按文件分块存放 → 一半样本标签错（knee 图像进 brain 分支）。
  旧脚本靠 `from utils.dataset import *` 仍能用旧函数，新旧名字无冲突。
- `utils/checkpoint.py`：统一存取（save/load_training_state、save/load_plain_state）
  + `load_ckpt(model, path, map_location, strict=False)` 自动识别 dict / 裸 state_dict。
- `utils/metrics.py`：`psnr_ssim(image, reference)`，data_range=1。
- `training/trainer.py`：`run_phase_training`（LDA 家族，phase 递增、scheduler 每 phase step）
  + `run_epoch_training`（基线，纯 epoch、scheduler 每 epoch step，支持裸 state_dict
  checkpoint 与 plain_name_fmt）。
- `training/config.py`：超参结构。
- `run.py`：`python run.py --list` / `python run.py <实验名>`。

### 2. 已迁移实验（17 个注册，全部固定 seed 对齐验证通过）

- LDA 家族：`ind`、`ind_init`、`univ`、`univ_sampling`、`univ_init_weights`
- 基线：`unet`、`dncn`、`humus`、`umri`
- InitCNN：`init`（单 acc）、`init_net`（5 acc 联合，zip tuple 整体一个 batch 单次 backward）
- Meta：`meta`（双层优化，内层 3 步 net_optim + 1 步 val 上 w_optim，循环写在实验文件里）
- 迁移微调：`transfer_lda`（合并旧 transfer.py + transfer_init.py）、
  `transfer_sampling`、`transfer_split`、`transfer_unet`、`transfer_humus`

文件布局（已拆成两个子包，`load_all()` 递归导入两个子包，注册名不变）：
- `training/experiments/train/`：从头训练，每个实验一个文件
- `training/experiments/transfer/`：微调，按模型分 `lda.py`（lda / sampling / split + `freeze_layers`）、
  `unet.py`、`humus.py`；UNet / HUMUS 的单 batch 步骤懒导入自 `train/unet.py`、`train/humus.py`

对齐方式：旧循环 vs 新管线逐 batch 比 loss + 最终参数，除 HUMUS 外全部逐位一致；
HUMUS 的 backward 本身非确定（oneDNN），按 allclose 判定。
带 tag bug 的实验（univ / umri / univ_init_weights）对齐时在新 Dataset 上临时覆盖成
legacy 循环标签以证明逐位等价，真实实验用正确标签。

### 3. 已删除的旧脚本（用户确认不再使用）

`train_ind_mamba.py`、`train_ind_VMamba.py`、`train_univ_KT.py`（Knowledge Transfer 特征迁移）、
`train_univ_MD.py`（Model Distillation 特征蒸馏）、`train_ML_univ.py`（多层 universal）。

### 4. transfer 用法

- `python run.py transfer_lda` 默认 = 旧 transfer_init.py（brain/knee→prostate，acc=5，n=100）
- 换配置直接调函数：`from training.experiments.transfer.lda import run_lda; run_lda(target='cardiac', ckpt_path='...')`
- `transfer_sampling`（4/8/12/15→10）、`transfer_split`（配对增广）、
  `transfer_unet` / `transfer_humus`（imagenet→fastMRI 40 张）均复刻旧脚本默认。

## 未完成 / 下一步

1. **notebook 迁移（进行中）**：论文结果由 ipynb 跑出（共 19 个）。目标布局：
   `eval/`（与 training 平级：evaluate.py + experiments/）、`results/`（评估输出）、
   `archive/`（探索类 notebook）。目录叫 eval 不叫 test，避免和 pytest 混淆。
   已读 universal.ipynb：纯评估 notebook，全部用 `anatomy_data` 逐切片算 PSNR/SSIM，
   不经过有 tag bug 的 `universal_data`，论文评估数字不受影响。
   notebook 已知问题：cell 13 没重置 PSNR_list（均值混入 cell 12 的结果）、
   cell 20 的 4 个 PSNR 是手敲的、mask 随机且无 seed 不可精确复现。
   步骤：① `eval/evaluate.py` 已完成（`evaluate(model, loader, predict_fn, device, seed)`，
   `lda_predict(device, tag)`），与 notebook 输出逐切片对上 ② `eval/experiments/universal.py`
   已完成：22 条评估按 cell 顺序列成 ENTRIES，`python -m eval.experiments.universal
   [--only 名字子串] [--limit N]`，结果写 `results/universal.csv` + `_per_slice.json`，
   `--only` 与已有结果合并；本地只有 12 条的 checkpoint，其余标 status=missing
   ③ `eval/experiments/common.py` 已抽出（`Entry`、`run_entry`、`run_table`），
   每个 notebook 只写 ENTRIES 表 + `build_model`；`eval/evaluate.py` 的 predict 函数：
   `lda_predict` / `unet_predict` / `humus_predict` / `umri_predict`，
   `evaluate(..., bn_train=False)` 见下
   ④ `eval/experiments/cross_dataset.py` 已完成：5 条（HUMUS-Net / LDA / UNet / Meta / UDnCn，
   都在 imagenet 测试集 acc=5 cartesian），checkpoint 本地都在，`--limit 20` 量级全部对上
   ⑤ `training/experiments/` 已拆成 `train/` 和 `transfer/`（纯移动，函数体与拆分前逐字符一致，
   `python run.py --list` 仍是 17 个）。
   **cross_dataset.ipynb 两处代码与保存的输出不符**：cell 8（UNet）加载后没调 `model.eval()`，
   BatchNorm 用的是 batch 统计量，保存的 31.37 / 0.899 是 train 模式的数；eval 模式约低
   0.5-0.7 dB。脚本里该条 `bn_train=True` 照搬 notebook，改成 `False` 即用 running stats
   （待用户定哪个算论文口径）。cell 14 写的是 `UDnCn(["imagenet"])`，但 checkpoint 含
   cifar10 的分支，按原写法 strict 加载会报错；脚本按 `('imagenet', 'cifar10')` 构造，前向不受影响。
   **universal.ipynb 有两处保存的输出与代码不符**：cell 10（现在加载的 start_3 checkpoint
   在 phase 15 下是 37.05 / 0.957，notebook 写的是 29.90 / 0.850，原因未查明）、
   cell 12（代码加载 sigma_0.1 checkpoint 得 24.87 / 0.524，notebook 的 36.94 / 0.952
   对应的是 `brain/checkpoints_5_sampling_cartesian_phase_15`）。论文若引用了这两个数需核对。
   CPU 上每条 200 切片约 4 分钟，抽查用 `--limit 20`。
   笛卡尔 mask 随机，只能对量级；radial 若确定性可逐位对。
   本地可编辑/执行 ipynb（nbformat 编辑、jupyter nbconvert --execute），
   且本地有数据和大部分 checkpoint，可在 CPU 上小规模验证。
   本地 CPU 进程内存上限较低：LDA 训练 batch=2 会 OOM / 崩溃（access violation），
   冒烟用 batch=1。下一个待迁：small_data_ablation、Meta、universal_sampling、
   initialization_h、universal_MRI、UNet-Transfer、HUMUS-Net、test、verification（评估类）；
   paper_figs、figures_siam 是画图；first_look / Mamba / VMamba_U_LDA / model_KT /
   model_distilation / analysis 是探索类（分类未逐一核实）。
2. **删旧代码**：`utils/dataset.py` 上半区的旧函数 + 已迁移的旧 train/transfer 脚本
   （等 notebook 迁完）。先 commit 当前改动再删，留回退点。
3. **GPU 完整验证**：本地 CPU 只做了裁小对齐（n=2~4、1 phase、1 epoch），
   未跑完整 256x256 训练。服务器无卡模式 2GB 内存 256x256 会 OOM，需 GPU 模式。
4. 可选：补 `transfer_unet` / `transfer_humus` 对齐（复用已验证循环，风险低）。

## 环境

- 本地：Windows，Python `D:\Software\anaconda\envs\transfer\python.exe`（torch 2.9.1+cpu）
- 服务器：`root@connect.westc.seetacloud.com -p 32704`
- 服务器代码路径：`/root/work/TL-MRI`
- 服务器 Python：`/root/miniconda3/bin/python`（torch 2.7.0+cu128，当前无 GPU）
- 服务器已装 `scikit-image`；`mamba_ssm` 未装
- 无卡模式：cgroup 内存上限 2GB（`/sys/fs/cgroup/memory.max`），256x256 模型在 CPU 上会 OOM

## 数据

服务器 `/root/work/TL-MRI/data/` 只放验证子集：每个 `.mat` 取前 20 个切片（256x256），
共 brain / knee / prostate / cardiac 的 train+test 8 个文件，约 211MB。
完整数据仍在本地 `data/`（约 10.8G，已被 `.gitignore` 忽略），真正训练时再传全量。
Meta 切分文件 `data/{brain,knee}/Meta_*_train/val.mat` 本地已存在。

## 同步方式

服务器**直连** GitHub 会超时；先执行 `source /etc/network_turbo`（AutoDL 学术加速）即可访问 GitHub。
本地↔服务器同步不依赖 GitHub，使用服务器裸仓库 `/root/git/TL-MRI.git`：

- 本地推送：`git push server <branch>`
- 服务器拉取：`cd /root/work/TL-MRI && git pull`
- 服务器提交后推送：`git push`（origin 指向服务器裸仓库）
- 需要读 GitHub 时先 `source /etc/network_turbo`

## 约定

- 一次只做一个可验证的小步
- 旧脚本保留可运行，新逻辑放 `training/`
- 不修改 `utils/model.py` 的数学逻辑，只做命名与结构调整
- 提交前先确认 `git status`，只提交预期文件
- PowerShell 内联 `python -c` 引号转义有问题 → 写临时 .py 再跑，用完即删
