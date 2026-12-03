"""迁移自 cross_dataset.ipynb：5 个模型在 imagenet 测试集上的评估（acc=5, cartesian, 200 切片）。

notebook 里每段都是"建模型 → 加载 checkpoint → 逐切片算 PSNR/SSIM"，
这里按 cell 顺序列成一张表（ENTRIES），一个脚本跑完，结果写到 results/。
跑表 / 写文件的流程在 eval/experiments/common.py。

本 notebook 特有的差异:
- 后处理按 notebook 原样保留：HUMUS-Net / UNet 只取 abs、不 clamp 到 [0, 1]，其余 clamp
- UNet 那段 notebook 没调 model.eval()，BatchNorm 用 batch 统计量；这里用 bn_train=True 照搬
- UDnCn 按 checkpoint 实际的 anatomies（imagenet + cifar10）构造，见 ENTRIES 里的说明

用法:
    python -m eval.experiments.cross_dataset                 # 全部
    python -m eval.experiments.cross_dataset --only unet     # 只跑名字含 unet 的条目
    python -m eval.experiments.cross_dataset --limit 20      # 每条只评估前 20 个切片（快速检查）
"""
from eval.evaluate import humus_predict, lda_predict, umri_predict, unet_predict
from eval.experiments.common import Entry, run_table
from utils.checkpoint import load_ckpt
from utils.humus_net import HUMUSNet
from utils.model import IndependentLDA, Meta
from utils.UNet_model import UNet
from utils.UMRI_model import UDnCn

N_PHASE = 15

# kind: humus: HUMUSNet | ind: IndependentLDA | unet: UNet | meta: Meta | umri: UDnCn
ENTRIES = [
    Entry('imagenet_humus', '2-4',
          'HUMUS_Net/universal/cross_dataset/checkpoints_imagenet_cartesian/checkpoint.pth',
          'imagenet', 5, 200, 'cartesian', 'humus'),
    Entry('imagenet_ind_800', '5-7',
          'universal_LDA/imagenet/checkpoints_5_sampling_cartesian_phase_15_samples_800/checkpoint.pth',
          'imagenet', 5, 200, 'cartesian'),
    # notebook cell 8 加载后没调 model.eval()：UNet 的 BatchNorm 用的是 batch 统计量（train 模式）。
    # 这里照搬（bn_train=True）以复现 notebook 的数字；改成 False 即用 running stats，
    # 前 20 个切片约低 0.5-0.7 dB（30.93 vs 31.68）
    Entry('imagenet_unet', '8-10',
          'UNet/universal/cross_dataset/checkpoints_imagenet_cartesian/checkpoint.pth',
          'imagenet', 5, 200, 'cartesian', 'unet', bn_train=True),
    Entry('imagenet_meta', '11-13',
          'Meta/universal/cross_dataset/imagenet_cartesian_5/checkpoint.pth',
          'imagenet', 5, 200, 'cartesian', 'meta', ('imagenet',), tag='imagenet'),
    # notebook 写的是 UDnCn(["imagenet"])，但 checkpoint 是在 imagenet + cifar10 上训练的（mode='dataset'），
    # 按 notebook 的写法 strict 加载会报 Unexpected key；这里按 checkpoint 实际包含的 anatomies 构造，
    # 前向只用 tag='imagenet' 的分支，结果不受影响
    Entry('imagenet_umri', '14-16',
          'universal_MRI/universal/cross_dataset/checkpoints_imagenet_cartesian/model_200.pth',
          'imagenet', 5, 200, 'cartesian', 'umri', ('imagenet', 'cifar10'), tag='imagenet'),
]


def build_model(entry, device):
    """按条目建模型并加载权重，返回 (model, predict_fn)。"""
    if entry.kind == 'humus':
        model = HUMUSNet()
        predict = humus_predict(device)
    elif entry.kind == 'ind':
        model = IndependentLDA(n_block=N_PHASE, channel_num=16)
        predict = lda_predict(device)
    elif entry.kind == 'unet':
        model = UNet()
        predict = unet_predict(device)
    elif entry.kind == 'meta':
        model = Meta(anatomies=list(entry.anatomies), channel_num=16, n_block=N_PHASE)
        predict = lda_predict(device, entry.tag)
    elif entry.kind == 'umri':
        model = UDnCn(list(entry.anatomies))
        predict = umri_predict(device, entry.tag)
    else:
        raise ValueError(f'未知模型类型: {entry.kind}')
    model.to(device)
    load_ckpt(model, entry.ckpt, device, strict=True)
    return model, predict


if __name__ == '__main__':
    run_table(ENTRIES, build_model, 'cross_dataset')
