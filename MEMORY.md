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

1. 模型类语义化重命名（`utils/model.py` 等），旧名保留为兼容别名：
   - `LDA` -> `IndependentLDA`
   - `Universal_LDA` -> `UniversalLDA`
   - `ML_Universal_LDA` -> `MultiLayerUniversalLDA`
   - `LDA_vis` -> `IndependentLDAWithCache`
   - `Universal_LDA_vis` -> `UniversalLDAWithCache`
   - `Meta` -> `MetaWeightedLDA`
   - `Init_CNN` -> `InitCNN`
   - `DnCn` / `UDnCn` -> `DnCNN` / `UniversalDnCNN`
   - `UNet` -> `ComplexUNet`
2. 27 个旧脚本顶部加 LEGACY 注释抬头（仅注释，不改逻辑）
3. 新增 `training/` 骨架：
   - `config.py`：DataConfig / TrainConfig
   - `checkpoint.py`：显式支持两种旧 checkpoint 格式
   - `trainer.py`：统一 phase / epoch 训练循环
   - `experiments/`：空注册表
   - `run.py`：统一入口，`python run.py --list`

## 未完成

- 尚未迁移任何实验到 `training/experiments/`
- 尚未做真实训练验证（服务器当前无 GPU，处于无卡模式）
- 数据（本地 `data/` 10.8G）尚未上传到服务器

## 环境

- 本地：Windows，Python `D:\Software\anaconda\envs\transfer\python.exe`
- 服务器：`root@connect.westc.seetacloud.com -p 32704`
- 服务器代码路径：`/root/work/TL-MRI`
- 服务器 Python：`/root/miniconda3/bin/python`（torch 2.7.0+cu128，当前无 GPU）
- 服务器已装 `scikit-image`；`mamba_ssm` 未装

## 同步方式

服务器无法访问 GitHub。已在服务器建立裸仓库 `/root/git/TL-MRI.git`。

- 本地推送：`git push server <branch>`
- 服务器拉取：`cd /root/work/TL-MRI && git pull`
- 服务器提交后推送：`git push`（origin 指向服务器裸仓库）

## 约定

- 一次只做一个可验证的小步
- 旧脚本保留可运行，新逻辑放 `training/`
- 不修改 `utils/model.py` 的数学逻辑，只做命名与结构调整
- 提交前先确认 `git status`，只提交预期文件
