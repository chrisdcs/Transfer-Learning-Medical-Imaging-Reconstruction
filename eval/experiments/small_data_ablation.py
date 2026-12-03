"""迁移自 small_data_ablation.ipynb：小样本迁移（cross-domain）消融，fastMRI 测试集 acc=5 cartesian。

notebook 用同一个测试 loader（fastMRI, acc=5, cartesian, n=1000），对 5 个模型分别加载
用 5 / 40 / 100 个微调样本训出来的 checkpoint，逐切片算平均 PSNR；
这里把每个 (模型, 样本数) 展开成一条，按 cell 顺序列成一张表（ENTRIES），一个脚本跑完，结果写到 results/。
跑表 / 写文件的流程在 eval/experiments/common.py。

未迁移的 cell:
- cell 6（DnCn）、cell 9（Independent LDA）：整段是字符串，等于被注释掉，notebook 里没运行、没输出
- cell 12-14、16-18：手敲的各模型 PSNR / 方差 + 画图；cell 15 纯画图

与 notebook 的差异 / notebook 的问题:
- notebook 只算 PSNR，这里 PSNR / SSIM 都算；mask 种子固定，每条用同一组 mask
  （notebook 五个模型循环各自消耗随机数，mask 各不相同，只能对量级）
- cell 10（U-LDA）：保存的输出是 NameError（small_data 未定义），这 3 个 checkpoint 在 notebook 里没跑出数，
  图里的 U-LDA 数值是手敲的；代码里也没调 model.eval()（LDA 无 BN / Dropout，不影响结果）
- cell 7 把结果记到 small_data['UDnCn']，画图读的是 small_data['U-MRI']（手敲）
- cell 14 / 18 手敲的 100 样本数值与 cell 8 / 11 保存的输出不一致：UNet 30.88 vs 30.035，Meta 30.93 vs 31.032
- cell 11（Meta）用 strict=False 加载，这里用 strict=True

用法:
    python -m eval.experiments.small_data_ablation               # 全部
    python -m eval.experiments.small_data_ablation --only humus  # 只跑名字含 humus 的条目
    python -m eval.experiments.small_data_ablation --limit 20    # 每条只评估前 20 个切片（快速检查）
"""
from eval.evaluate import humus_predict, lda_predict, umri_predict, unet_predict
from eval.experiments.common import Entry, run_table
from utils.checkpoint import load_ckpt
from utils.humus_net import HUMUSNet
from utils.model import Meta, UniversalLDA
from utils.UNet_model import UNet
from utils.UMRI_model import UDnCn

N_PHASE = 15
ANATOMIES = ('imagenet', 'fastMRI')  # 迁移微调的通用模型：源域 imagenet + 目标域 fastMRI，前向 tag='fastMRI'

# kind: humus: HUMUSNet | umri: UDnCn | unet: UNet | univ: UniversalLDA | meta: Meta
# 所有条目共用 notebook 的测试集: fastMRI, acc=5, cartesian, n=1000
ENTRIES = [
    # cell 5
    Entry('fastMRI_humus_n5', '5',
          'trained_models/humus_net/fastMRI/checkpoints_transfer_5_cartesian_samples_5/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'humus'),
    Entry('fastMRI_humus_n40', '5',
          'trained_models/humus_net/fastMRI/checkpoints_transfer_5_cartesian_samples_40/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'humus'),
    # notebook 写的这个目录本地不存在（只有不带 _5 的 checkpoints_transfer_cartesian_samples_100），
    # 照 notebook 原样写，结果里标 status=missing
    Entry('fastMRI_humus_n100', '5',
          'trained_models/humus_net/fastMRI/checkpoints_transfer_5_cartesian_samples_100/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'humus'),
    # cell 7
    Entry('fastMRI_umri_n5', '7',
          'trained_models/umri/fastMRI/transfer_MD_cartesian_5_samples_5/model_100.pth',
          'fastMRI', 5, 1000, 'cartesian', 'umri', ANATOMIES, tag='fastMRI'),
    Entry('fastMRI_umri_n40', '7',
          'trained_models/umri/fastMRI/transfer_MD_cartesian_5_samples_40/model_100.pth',
          'fastMRI', 5, 1000, 'cartesian', 'umri', ANATOMIES, tag='fastMRI'),
    Entry('fastMRI_umri_n100', '7',
          'trained_models/umri/fastMRI/transfer_MD_cartesian_5_samples_100/model_100.pth',
          'fastMRI', 5, 1000, 'cartesian', 'umri', ANATOMIES, tag='fastMRI'),
    # cell 8
    Entry('fastMRI_unet_n5', '8',
          'trained_models/unet/fastMRI/checkpoints_transfer_5_sampling_cartesian_samples_5/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'unet'),
    Entry('fastMRI_unet_n40', '8',
          'trained_models/unet/fastMRI/checkpoints_transfer_5_sampling_cartesian_samples_40/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'unet'),
    Entry('fastMRI_unet_n100', '8',
          'trained_models/unet/fastMRI/checkpoints_transfer_5_sampling_cartesian_samples_100/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'unet'),
    # cell 10
    Entry('fastMRI_univ_transfer_n5', '10',
          'trained_models/lda/fastMRI/checkpoints_transfer_5_cartesian_samples_5_split_init_training/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'univ', ANATOMIES, tag='fastMRI'),
    Entry('fastMRI_univ_transfer_n40', '10',
          'trained_models/lda/fastMRI/checkpoints_transfer_5_cartesian_samples_40_split_init_training/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'univ', ANATOMIES, tag='fastMRI'),
    Entry('fastMRI_univ_transfer_n100', '10',
          'trained_models/lda/fastMRI/checkpoints_transfer_5_cartesian_samples_100_split_init_training/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'univ', ANATOMIES, tag='fastMRI'),
    # cell 11
    Entry('fastMRI_meta_n5', '11',
          'trained_models/meta/fastMRI/cartesian_5_transfer_samples_5/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'meta', ANATOMIES, tag='fastMRI'),
    Entry('fastMRI_meta_n40', '11',
          'trained_models/meta/fastMRI/cartesian_5_transfer_samples_40/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'meta', ANATOMIES, tag='fastMRI'),
    Entry('fastMRI_meta_n100', '11',
          'trained_models/meta/fastMRI/cartesian_5_transfer_samples_100/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'meta', ANATOMIES, tag='fastMRI'),
]


def build_model(entry, device):
    """按条目建模型并加载权重，返回 (model, predict_fn)。"""
    if entry.kind == 'humus':
        model = HUMUSNet()
        predict = humus_predict(device)
    elif entry.kind == 'umri':
        model = UDnCn(list(entry.anatomies))
        predict = umri_predict(device, entry.tag)
    elif entry.kind == 'unet':
        model = UNet()
        predict = unet_predict(device)
    elif entry.kind == 'univ':
        model = UniversalLDA(n_block=N_PHASE, anatomies=list(entry.anatomies), channel_num=16)
        predict = lda_predict(device, entry.tag)
    elif entry.kind == 'meta':
        model = Meta(anatomies=list(entry.anatomies), channel_num=16, n_block=N_PHASE)
        predict = lda_predict(device, entry.tag)
    else:
        raise ValueError(f'未知模型类型: {entry.kind}')
    model.to(device)
    load_ckpt(model, entry.ckpt, device, strict=True)
    return model, predict


if __name__ == '__main__':
    run_table(ENTRIES, build_model, 'small_data_ablation')
