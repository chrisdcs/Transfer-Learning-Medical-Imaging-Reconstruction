"""迁移自 universal_sampling.ipynb：brain 测试集上跨采样率迁移（cross-sampling）各模型的评估。

notebook 里是 5 段"建模型 → 加载 checkpoint → 逐切片算 PSNR/SSIM"，每段用的采样率不同
（HUMUS-Net / Meta 3.33，UNet 4，Independent LDA 6.66，UDnCn 5），都是 brain 测试集 200 切片 cartesian；
这里按 cell 顺序列成一张表（ENTRIES），一个脚本跑完，结果写到 results/。
跑表 / 写文件的流程在 eval/experiments/common.py。

未迁移的 cell:
- cell 1、5、13：纯 import（没有训练 cell，也没有画图 cell）

与 notebook 的差异 / notebook 的问题:
- 5 段都没调 model.eval()，这里统一用 eval 模式：UNet / UDnCn 的 BatchNorm 在 notebook 里用的是
  batch 统计量，HUMUS-Net 的 DropPath 在 notebook 里是开着的，这 3 条会和 notebook 保存的输出有差别；
  Meta / Independent LDA 没有 BN / Dropout，不受影响
- cell 10-12、15 的 loader 是 shuffle=True，这里不 shuffle（全量评估不影响均值）
- cell 2 的 HUMUS-Net 路径本地不存在，cell 14 的 UDnCn 路径在 notebook 里没被改写成新布局，
  见 ENTRIES 里的说明

用法:
    python -m eval.experiments.universal_sampling                 # 全部
    python -m eval.experiments.universal_sampling --only unet     # 只跑名字含 unet 的条目
    python -m eval.experiments.universal_sampling --limit 20      # 每条只评估前 20 个切片（快速检查）
"""
from eval.evaluate import humus_predict, lda_predict, umri_predict, unet_predict
from eval.experiments.common import Entry, run_table
from utils.checkpoint import load_ckpt
from utils.humus_net import HUMUSNet
from utils.model import IndependentLDA, Meta
from utils.UNet_model import UNet
from utils.UMRI_model import UDnCn

N_PHASE = 15
SAMPLING_TAGS = ('10', '5', '3')  # 跨采样率的通用模型：训练时用的采样率标签

# kind: humus: HUMUSNet | unet: UNet | meta: Meta | ind: IndependentLDA | umri: UDnCn
ENTRIES = [
    # notebook 写的 trained_models/humus_net/universal/checkpoints_brain_cross_sampling_cartesian/checkpoint.pth
    # 本地不存在（brain cross-sampling 的 HUMUS-Net checkpoint 实际在 universal/cross_sampling/ 下），
    # 照 notebook 原样写，结果里标 status=missing
    Entry('brain_humus_sampling_3.33', '2-4',
          'trained_models/humus_net/universal/checkpoints_brain_cross_sampling_cartesian/checkpoint.pth',
          'brain', 3.33, 200, 'cartesian', 'humus'),
    Entry('brain_unet_transfer_sampling_4', '6-8',
          'trained_models/unet/brain/checkpoints_transfer_4_sampling_cartesian_samples_100/checkpoint.pth',
          'brain', 4, 200, 'cartesian', 'unet'),
    Entry('brain_meta_sampling_3.33', '9-10',
          'trained_models/meta/universal/brain_cross_sampling_cartesian/checkpoint.pth',
          'brain', 3.33, 200, 'cartesian', 'meta', SAMPLING_TAGS, tag='3'),
    Entry('brain_ind_6.66_n100', '11-12',
          'trained_models/lda/brain/checkpoints_6.66_sampling_cartesian_phase_15_samples_100/checkpoint.pth',
          'brain', 6.66, 200, 'cartesian'),
    # notebook 用 os.path.join("universal_MRI", "universal", f"{anatomy}_{mask}_MD") 拼的旧路径没被改写，
    # 这里按 universal_MRI/ → trained_models/umri/ 的新布局写
    Entry('brain_umri_sampling_5', '14-15',
          'trained_models/umri/universal/brain_cartesian_MD/model_200.pth',
          'brain', 5, 200, 'cartesian', 'umri', SAMPLING_TAGS, tag='5'),
]


def build_model(entry, device):
    """按条目建模型并加载权重，返回 (model, predict_fn)。"""
    if entry.kind == 'humus':
        model = HUMUSNet()
        predict = humus_predict(device)
    elif entry.kind == 'unet':
        model = UNet()
        predict = unet_predict(device)
    elif entry.kind == 'meta':
        model = Meta(anatomies=list(entry.anatomies), channel_num=16, n_block=N_PHASE)
        predict = lda_predict(device, entry.tag)
    elif entry.kind == 'ind':
        model = IndependentLDA(n_block=N_PHASE, channel_num=16)
        predict = lda_predict(device)
    elif entry.kind == 'umri':
        model = UDnCn(list(entry.anatomies))
        predict = umri_predict(device, entry.tag)
    else:
        raise ValueError(f'未知模型类型: {entry.kind}')
    model.to(device)
    load_ckpt(model, entry.ckpt, device, strict=True)
    return model, predict


if __name__ == '__main__':
    run_table(ENTRIES, build_model, 'universal_sampling')
