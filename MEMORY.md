# 项目记忆（重构中）

## 目标

把原来"脚本重复、命名混乱、靠注释切换配置"的代码重构成：模型语义化命名、配置显式、
训练循环去重、每个实验能独立跑。论文结果原先由 19 个 notebook 产出，正在迁成脚本。

## 分支 / 提交

`refactor/training-cleanup`，基线 `main`（`e59a3ce`）。
最近：`72b084d` eval 包 + experiments 拆分 · `12a27f2` 根目录清理 · `7aa2a6a` checkpoint 归位。
未提交：README 重写、6 个新 eval 脚本、MEMORY.md。

## 目录

```
run.py            python run.py --list / python run.py <实验名>
utils/            model.py, model1.py, UNet_model.py, humus_net.py, UMRI_model.py,
                  dataset.py(只有 dict 版), checkpoint.py, metrics.py, compressed_sensing.py
training/         trainer.py(两种循环), config.py,
                  experiments/train/(12 个从头训练), experiments/transfer/(lda, unet, humus)
eval/             evaluate.py(统一循环 + 4 个 predict), experiments/(每个 notebook 一个脚本)
results/          评估 csv + 逐切片 json；results/logs/ 放训练日志
figures/  notebooks/(+archive/)  trained_models/{lda,unet,humus_net,meta,umri}  scripts/  data/
```

`python run.py --list` 仍是 17 个注册实验。trained_models 下 checkpoint 共 13.6 GB（未跟踪）。

## 评估脚本现状

`python -m eval.experiments.<名字> [--only 子串] [--limit N] [--out-dir results]`，
缺失 checkpoint 标 `status=missing` 不中断。`ENTRIES` 按 notebook cell 顺序。

| 脚本 | 条目 | 本机有 ckpt | 说明 |
|---|---|---|---|
| universal | 22 | 12 | 已验证 |
| cross_dataset | 5 | 5 | 已验证（LIMIT 20 量级对上） |
| small_data_ablation | 15 | 8 | 已导入，未跑全表 |
| universal_sampling | 5 | 3 | 已导入 |
| universal_mri | 17 | 10 | 2 条 radial 全量逐位对上 |
| meta | 6 | 3 | 已导入 |
| unet_transfer | 7 | 4 | 已导入 |
| humus_net | 7 | 5 | 跑过 limit 2 |

## 下一步

1. ~~`initialization_h.ipynb` 迁移~~：已确认该 notebook 只做参数查看 / 手动权重混合，无评估内容，**已删除**。
2. ~~把 `universal_mri.py` 里的本地 `dncn_predict` 并入 `eval/evaluate.py`~~：**已完成**，`universal_mri.py` 改用 import。
3. ~~评估脚本各抽查 2 条 `--limit 20` 对量级~~：**已完成**，8 个脚本全部无报错、量级正常（PSNR 24–37 dB），刚重构的 universal_mri 也通过。
4. 跑全量写 `results/`，作论文数字。**暂缓**——本机 CPU 慢，等上服务器再跑。
5. 服务器同步：checkpoint 也要挪成 trained_models/（命令见下），`git pull` 后验证。**暂缓**——等上服务器时一起做。

## notebook 已知问题（迁移时以代码为准，已在各脚本注释）

- universal.ipynb cell 10 / 12 保存输出与代码加载的 checkpoint 不符（cell 12 的输出对应
  `brain/checkpoints_5_sampling_cartesian_phase_15`）；cell 13 用 acc=5 cartesian loader 测
  10 radial 的 ckpt；cell 13 没重置 PSNR_list；cell 38-40 漏 `channel_num`。
- cross_dataset.ipynb cell 8（UNet）没调 `model.eval()`，保存的 31.37/0.899 是 train 模式，
  **已统一改成 eval 模式**（低约 0.5-0.7 dB，论文若引用需重跑）；cell 14 写 `UDnCn(["imagenet"])`
  但 ckpt 含 cifar10 分支，脚本按实际 anatomies 构造。
- universal_MRI.ipynb cell 26 原代码跑不通（沿用 cross-sampling 模型但 tag='knee'），保存输出来自
  `universal/radial_5_MD`；cell 29 `UDnCn(['imagenet'])` 与 ckpt 不符。
- small_data_ablation.ipynb cell 10 保存输出是 NameError，图里 U-LDA 数字是手敲；
  cell 14/18 手敲值与 cell 8/11 输出不一致。
- test.ipynb / verification.ipynb 无评估内容，可直接归档；figures_siam / paper_figs 是画图。

## 环境

- 本地：Windows + `D:\Software\anaconda\envs\transfer\python.exe`（torch 2.9.1+cpu）。
  CPU 内存紧：LDA 训练 batch=2 会崩溃，冒烟用 batch=1；评估 batch 恒为 1。
- PowerShell 5 内联 `python -c` 引号不可靠 → 写临时 .py 再跑，用完删。
- 服务器：`root@connect.westc.seetacloud.com -p 32704`，代码 `/root/work/TL-MRI`，
  `source /etc/network_turbo` 后能访问 GitHub；本地↔服务器用裸仓库 `git push server`。
- 服务器 checkpoint 迁移命令：
  `cd /root/work/TL-MRI && mkdir -p trained_models && mv universal_LDA trained_models/lda && mv UNet trained_models/unet && mv HUMUS_Net trained_models/humus_net && mv Meta trained_models/meta && mv universal_MRI trained_models/umri && git pull`

## 注意

**仓库在 WPS 云盘同步目录里**：删掉的文件 / 旧目录会被同步客户端重新创建（空目录），
改过的文件也可能被回滚成旧版本。操作前先暂停同步，或在冲突后 `git checkout -- <路径>` 恢复。
