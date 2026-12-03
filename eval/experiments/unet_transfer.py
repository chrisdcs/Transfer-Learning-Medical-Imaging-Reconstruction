"""迁移自 UNet-Transfer.ipynb：Complex UNet 的 universal / 迁移 / 跨域 checkpoint 在测试集上的评估。

notebook 里每段都是"建模型 → 加载 checkpoint → 逐切片算 PSNR/SSIM"，
这里按 cell 顺序列成一张表（ENTRIES），一个脚本跑完，结果写到 results/。
跑表 / 写文件的流程在 eval/experiments/common.py。

跳过的 cell:
- 1-4: import 和 notebook 内自定义的 UNet 类（与 utils.UNet_model.UNet 逐行相同）
- 5: brain radial 从头训练（存盘代码被注释掉了，没有产出 checkpoint）
- 11-13、16-19: 迁移微调（cardiac / prostate，各 100 epoch），训练类

与 notebook 的差异 / 需要注意:
- notebook 所有评估都没有调 model.eval()，BatchNorm 用的是 batch 统计量（batch_size=1）。
  这里统一用 eval 模式（running stats），数字和 notebook 保存的会有出入
- cardiac / prostate 两条 notebook 评估的是迁移训练后留在内存里的模型（cell 13 / 19，epoch 100），
  这里改为加载训练循环在同一状态存下的 checkpoint.pth
- 后处理照 notebook 原样：只取 abs，不 clamp 到 [0, 1]
- cifar10 那条 notebook 写的是 n=400，但测试集只有 100 个切片；照搬 n=400

用法:
    python -m eval.experiments.unet_transfer                 # 全部
    python -m eval.experiments.unet_transfer --only brain    # 只跑名字含 brain 的条目
    python -m eval.experiments.unet_transfer --limit 20      # 每条只评估前 20 个切片（快速检查）
"""
from eval.evaluate import unet_predict
from eval.experiments.common import Entry, run_table
from utils.checkpoint import load_ckpt
from utils.UNet_model import UNet

# 全部是 UNet，kind 统一记为 'unet'
ENTRIES = [
    Entry('brain_unet_universal_cart', '6-8',
          'trained_models/unet/universal/checkpoints_5_sampling_cartesian/checkpoint.pth',
          'brain', 5, 200, 'cartesian', 'unet'),
    Entry('knee_unet_universal_cart', '9-10',
          'trained_models/unet/universal/checkpoints_5_sampling_cartesian/checkpoint.pth',
          'knee', 5, 200, 'cartesian', 'unet'),
    # notebook 评估的是 cell 13 迁移训练后留在内存里的模型（epoch 100），
    # 这里改为加载训练循环在同一状态存下的 checkpoint.pth
    Entry('cardiac_unet_transfer_cart', '13-15',
          'trained_models/unet/cardiac/checkpoints_transfer_5_sampling_cartesian_samples_100/checkpoint.pth',
          'cardiac', 5, 200, 'cartesian', 'unet'),
    # 同上，对应 cell 19 的迁移训练（epoch 100）
    Entry('prostate_unet_transfer_cart', '19-21',
          'trained_models/unet/prostate/checkpoints_transfer_5_sampling_cartesian_samples_100/checkpoint.pth',
          'prostate', 5, 200, 'cartesian', 'unet'),
    Entry('fastMRI_unet_transfer_cart', '22-24',
          'trained_models/unet/fastMRI/checkpoints_transfer_5_sampling_cartesian_samples_100/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'unet'),
    Entry('stanford_unet_transfer_cart', '25-27',
          'trained_models/unet/stanford/checkpoints_transfer_5_sampling_cartesian_samples_100/checkpoint.pth',
          'stanford', 5, 1000, 'cartesian', 'unet'),
    Entry('cifar10_unet_crossdomain', '28-29',
          'trained_models/unet/universal/cross_domain/checkpoints_5_cartesian/checkpoint.pth',
          'cifar10', 5, 400, 'cartesian', 'unet'),
]


def build_model(entry, device):
    """按条目建模型并加载权重，返回 (model, predict_fn)。"""
    model = UNet()
    predict = unet_predict(device)
    model.to(device)
    load_ckpt(model, entry.ckpt, device, strict=True)
    return model, predict


if __name__ == '__main__':
    run_table(ENTRIES, build_model, 'unet_transfer')
