"""迁移自 universal.ipynb：LDA 家族 checkpoint 在测试集上的评估。

notebook 里是十几段"建模型 → 加载 checkpoint → 逐切片算 PSNR/SSIM"的重复代码，
这里按 notebook 的 cell 顺序列成一张表（ENTRIES），一个脚本跑完，结果写到 results/。
跑表 / 写文件的流程在 eval/experiments/common.py。

本 notebook 特有的差异:
- 每条独立统计，不再累加到前一条的列表（notebook cell 13 的均值混入了 cell 12 的结果）
- cell 38-40 构造 UniversalLDA 时漏了 channel_num，这里补上 16

用法:
    python -m eval.experiments.universal                 # 全部
    python -m eval.experiments.universal --only knee     # 只跑名字含 knee 的条目
    python -m eval.experiments.universal --limit 20      # 每条只评估前 20 个切片（快速检查）
"""
from eval.evaluate import lda_predict
from eval.experiments.common import Entry, run_table
from utils.checkpoint import load_ckpt
from utils.model import IndependentLDA, UniversalLDA

N_PHASE = 15  # notebook 里所有模型都是 n_block=15

# kind: ind: IndependentLDA | univ: UniversalLDA | mamba: Mamba_LDA
ENTRIES = [
    Entry('brain_univ_init_cart', '9-10',
          'trained_models/lda/universal_init_weights/checkpoints_5_sampling_cartesian_start_3/checkpoint.pth',
          'brain', 5, 200, 'cartesian', 'univ', ('brain', 'knee'), tag='brain'),
    Entry('brain_ind_sigma0.1', '11-12',
          'trained_models/lda/brain/checkpoints_5_sampling_cartesian_phase_15_samples_400_sigma_0.1/checkpoint.pth',
          'brain', 5, 200, 'cartesian'),
    # notebook 用的是上一条的 brain_loader（acc=5 cartesian），和 checkpoint 名里的 10 radial 不一致，这里照搬
    Entry('brain_univ_10r', '13',
          'trained_models/lda/universal/checkpoints_10_sampling_radial/checkpoint.pth',
          'brain', 5, 200, 'cartesian', 'univ', ('brain', 'knee'), tag='brain'),
    Entry('cardiac_transfer_split', '14-16',
          'trained_models/lda/cardiac/checkpoints_transfer_5_sampling_cartesian_samples_100_split_init_training/checkpoint.pth',
          'cardiac', 5, 200, 'cartesian', 'univ', ('brain', 'knee'), add_anatomy='cardiac', tag='cardiac'),
    Entry('prostate_transfer_split_n5', '18-19',
          'trained_models/lda/prostate/checkpoints_transfer_5_sampling_cartesian_samples_5_split_init_training/checkpoint.pth',
          'prostate', 5, 200, 'cartesian', 'univ', ('brain', 'knee'), add_anatomy='prostate', tag='prostate'),
    Entry('prostate_ind_radial_n100', '21-22',
          'trained_models/lda/prostate/checkpoints_5_sampling_radial_samples_100/checkpoint.pth',
          'prostate', 5, 200, 'radial'),
    Entry('prostate_ind_cart_n200', '23-24',
          'trained_models/lda/prostate/checkpoints_5_sampling_cartesian_200/checkpoint.pth',
          'prostate', 5, 200, 'cartesian'),
    Entry('brain_mamba_10r', '25-28',
          'trained_models/lda/brain/checkpoints_Mamba_10_sampling_radial_inexact/checkpoint.pth',
          'brain', 5, 200, 'cartesian', 'mamba'),
    Entry('knee_univ_init_radial', '29-30',
          'trained_models/lda/universal_init_weights/checkpoints_5_sampling_radial_start_3/checkpoint.pth',
          'knee', 5, 200, 'radial', 'univ', ('brain', 'knee'), tag='knee'),
    Entry('knee_ind_radial', '31-32',
          'trained_models/lda/knee/checkpoints_5_sampling_radial/checkpoint.pth',
          'knee', 5, 200, 'radial'),
    Entry('cardiac_transfer_init_radial', '33-34',
          'trained_models/lda/cardiac/checkpoints_transfer_5_sampling_radial_samples_100_init_3/checkpoint.pth',
          'cardiac', 5, 200, 'radial', 'univ', ('brain', 'knee', 'cardiac'), tag='cardiac'),
    Entry('cardiac_ind_radial_n100', '36-37',
          'trained_models/lda/cardiac/checkpoints_5_sampling_radial_samples_100/checkpoint.pth',
          'cardiac', 5, 200, 'radial'),
    Entry('cardiac_univ6_ckpt7_phase6', '38-39',
          'trained_models/lda/cardiac/checkpoints_universal_6/checkpoint_7.pth',
          'cardiac', 5, 200, 'radial', 'univ', ('brain', 'knee', 'cardiac'), tag='cardiac', phase=6),
    Entry('cardiac_univ6_phase15', '40',
          'trained_models/lda/cardiac/checkpoints_universal_6/checkpoint.pth',
          'cardiac', 5, 200, 'radial', 'univ', ('brain', 'knee', 'cardiac'), tag='cardiac', phase=15),
    Entry('fastMRI_ind_800', '41-42',
          'trained_models/lda/fastMRI/checkpoints_5_sampling_cartesian_phase_15_samples_800/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian'),
    Entry('fastMRI_ind_100', '43-44',
          'trained_models/lda/fastMRI/checkpoints_5_sampling_cartesian_phase_15_samples_100/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian'),
    Entry('brain_univ_sampling_3.33', '45-47',
          'trained_models/lda/universal_init_weights/cross_sampling/checkpoints_brain_cartesian/checkpoint.pth',
          'brain', 3.33, 1000, 'cartesian', 'univ', ('10', '5', '3'), tag='3'),
    Entry('brain_transfer_sampling_4', '48-50',
          'trained_models/lda/brain/checkpoints_transfer_4_sampling_cartesian_samples_100_split_init_training/checkpoint.pth',
          'brain', 4, 1000, 'cartesian', 'univ', ('10', '5', '3', '4'), tag='4'),
    Entry('stanford_transfer', '51-53',
          'trained_models/lda/stanford/checkpoints_transfer_5_cartesian_samples_100_split_init_training/checkpoint.pth',
          'stanford', 5, 1000, 'cartesian', 'univ', ('imagenet', 'stanford'), tag='stanford'),
    Entry('fastMRI_transfer_simple', '54-56',
          'trained_models/lda/fastMRI/checkpoints_transfer_5_cartesian_samples_100_simple/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'univ', ('imagenet', 'fastMRI'), tag='fastMRI'),
    Entry('cifar10_univ_crossdomain', '57-58',
          'trained_models/lda/universal_init_weights/cross_domain/checkpoints_5_cartesian/checkpoint.pth',
          'cifar10', 5, 200, 'cartesian', 'univ', ('imagenet', 'cifar10'), tag='cifar10'),
    Entry('cifar10_ind_400', '59-60',
          'trained_models/lda/cifar10/checkpoints_5_sampling_cartesian_phase_15_samples_400/checkpoint.pth',
          'cifar10', 5, 200, 'cartesian'),
]


def build_model(entry, device):
    """按条目建模型并加载权重，返回 (model, predict_fn)。"""
    if entry.kind == 'ind':
        model = IndependentLDA(n_block=N_PHASE, channel_num=16)
        predict = lda_predict(device)
    elif entry.kind == 'univ':
        model = UniversalLDA(n_block=N_PHASE, anatomies=list(entry.anatomies), channel_num=16)
        if entry.add_anatomy:
            model.add_anatomy(entry.add_anatomy, out_feats=16)
        predict = lda_predict(device, entry.tag)
    elif entry.kind == 'mamba':
        from utils.model1 import Mamba_LDA  # 需要 mamba_ssm，用到时才导入
        model = Mamba_LDA(n_block=N_PHASE, channel_num=16)
        predict = lda_predict(device)
    else:
        raise ValueError(f'未知模型类型: {entry.kind}')
    model.to(device)
    load_ckpt(model, entry.ckpt, device, strict=True)
    return model, predict


if __name__ == '__main__':
    run_table(ENTRIES, build_model, 'universal')
