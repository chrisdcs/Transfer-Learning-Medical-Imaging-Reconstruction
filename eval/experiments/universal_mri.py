"""迁移自 universal_MRI.ipynb：DnCn / UDnCn 各 checkpoint 在测试集上的评估。

notebook 里是十几段"建模型 → 加载 checkpoint → 逐切片算 PSNR/SSIM"的重复代码，
这里按 notebook 的 cell 顺序列成一张表（ENTRIES），一个脚本跑完，结果写到 results/。
跑表 / 写文件的流程在 eval/experiments/common.py。

跳过的 cell（训练已迁到 training/）:
- cell 2-3 / 7-8 / 12-13 / 15-16 / 21：各解剖独立 DnCn 的训练（cell 21 的 imagenet 模型训练后 notebook 里没评估）
- cell 22-23：brain + knee 通用 UDnCn 的训练
- cell 29-31 / 35-37 / 40-42 / 45-48 / 51-53：蒸馏 / 迁移微调的训练及其准备（建模型、冻结参数）
- cell 1 / 30 / 38 / 47 / 55：import、attention_loss、gc、空操作

与 notebook 的差异:
- 路径：notebook 里还是 universal_MRI/ 前缀（只有 cell 57 改过），这里换成 trained_models/umri/
- 后处理不变：输出 abs 后 clamp 到 [0, 1]
- cell 26：notebook 用的是 cell 24 的 cross-sampling 模型（anatomies 为 10/5/3，没有 knee 分支），
  tag='knee' 按原代码会 KeyError，保存的输出只能来自含 knee 分支的 brain + knee 通用模型。
  本地这样的 checkpoint 有 4 个，其中 radial_5_MD 全量重跑得 31.8551 / 0.7770，
  与保存的输出逐位一致（不带 _MD 的 radial_5 是 31.7545 / 0.7744），这里取 radial_5_MD
- cell 32-34：notebook cell 29 把 universal_model 建成 UDnCn(['imagenet'])，
  但 cartesian_5_MD 这个 checkpoint 含 brain / knee 两个分支，按原写法 strict 加载会报错；
  这里按 checkpoint 实际的 anatomies 构造
- notebook 只有 cell 29 调过 model.eval()；DnCn / UDnCn 没有 BatchNorm / Dropout，train / eval 结果相同，
  这里统一 eval 模式
- cell 25-28 的测试 loader 是 shuffle=True，不影响全量均值；这里统一不 shuffle

用法:
    python -m eval.experiments.universal_mri                 # 全部
    python -m eval.experiments.universal_mri --only knee     # 只跑名字含 knee 的条目
    python -m eval.experiments.universal_mri --limit 20      # 每条只评估前 20 个切片（快速检查）
"""
import torch

from eval.evaluate import umri_predict
from eval.experiments.common import Entry, run_table
from utils.checkpoint import load_ckpt
from utils.UMRI_model import DnCn, UDnCn

# kind: ind: DnCn（独立模型）| umri: UDnCn（通用模型）
ENTRIES = [
    Entry('brain_ind_cart_4', '4-6',
          'trained_models/umri/brain/cartesian_4/model_100.pth',
          'brain', 4, 200, 'cartesian', 'ind'),
    Entry('knee_ind_radial_5', '9-11',
          'trained_models/umri/knee/radial_5/model_100.pth',
          'knee', 5, 200, 'radial', 'ind'),
    Entry('cardiac_ind_cart_5', '12-14',
          'trained_models/umri/cardiac/cartesian_5/model_100.pth',
          'cardiac', 5, 200, 'cartesian', 'ind'),
    # notebook 是 universal_MRI/prostate/cartesian_5，本地没有（prostate/ 下只有 cross_anatomy / transfer）
    Entry('prostate_ind_cart_5', '15-17',
          'trained_models/umri/prostate/cartesian_5/model_100.pth',
          'prostate', 5, 200, 'cartesian', 'ind'),
    Entry('fastMRI_ind_cart_crossdataset', '18-20',
          'trained_models/umri/fastMRI/cross_dataset/checkpoints_fastMRI_cartesian/model_100.pth',
          'fastMRI', 5, 1000, 'cartesian', 'ind'),
    Entry('brain_univ_sampling_3.33', '24-25',
          'trained_models/umri/universal/brain_cartesian/model_200.pth',
          'brain', 3.33, 200, 'cartesian', 'umri', ('10', '5', '3'), tag='3'),
    # notebook 用的是上一条的 cross-sampling 模型，tag='knee' 会 KeyError（见文件头）；
    # 这里换成 radial_5_MD：全量重跑得 31.8551 / 0.7770，与 notebook 保存的输出逐位一致
    Entry('knee_univ_radial_5_MD', '26',
          'trained_models/umri/universal/radial_5_MD/model_200.pth',
          'knee', 5, 200, 'radial', 'umri', ('brain', 'knee'), tag='knee'),
    # notebook 是 universal_MRI/brain/model_100.pth，本地没有；
    # 它在 acc=3.33 cartesian 上评估，本地同设置的是 brain/cartesian_3.33/model_100.pth
    Entry('brain_ind_sampling_3.33', '27',
          'trained_models/umri/brain/model_100.pth',
          'brain', 3.33, 200, 'cartesian', 'ind'),
    # notebook 是 universal_MRI/knee/model_100.pth，本地没有；
    # 保存的输出（31.6608 / 0.7742）与 cell 11 的 knee/radial_5 一致，应是同一个模型
    Entry('knee_ind_radial_5_cell28', '28',
          'trained_models/umri/knee/model_100.pth',
          'knee', 5, 200, 'radial', 'ind'),
    # notebook 是 universal_MRI/universal/cartesian_5_MD，构造见文件头
    Entry('brain_univ_MD_cart_5', '32-33',
          'trained_models/umri/universal/cartesian_5_MD/model_200.pth',
          'brain', 5, 200, 'cartesian', 'umri', ('brain', 'knee'), tag='brain'),
    Entry('knee_univ_MD_cart_5', '34',
          'trained_models/umri/universal/cartesian_5_MD/model_200.pth',
          'knee', 5, 200, 'cartesian', 'umri', ('brain', 'knee'), tag='knee'),
    # cell 37 / 42 / 53 微调后的模型（notebook 直接评估内存里的模型，不重新加载），
    # checkpoint 路径按各自训练 cell 的 save_folder 写。这三个目录本地都没有；
    # 分支结构相同（ASPINs 的 anatomies 一致）的候选依次是
    # cardiac/transfer、prostate/transfer、prostate/transfer_MD
    Entry('cardiac_transfer_univ', '37-39',
          'trained_models/umri/cardiac/transfer_radial/model_100.pth',
          'cardiac', 5, 200, 'cartesian', 'umri', ('brain', 'knee', 'cardiac'), tag='cardiac'),
    Entry('prostate_transfer_univ_n40', '42-44',
          'trained_models/umri/prostate/transfer_cartesian_samples_40/model_100.pth',
          'prostate', 5, 200, 'cartesian', 'umri', ('brain', 'knee', 'prostate'), tag='prostate'),
    # notebook 是 universal_MRI/stanford/cross_dataset/transfer_MD_cartesian_5，本地没有这个目录；
    # 同名目录在 stanford/ 下（没有 cross_dataset 一层），分支为 imagenet + stanford
    Entry('stanford_transfer_univ', '49-50',
          'trained_models/umri/stanford/cross_dataset/transfer_MD_cartesian_5/model_100.pth',
          'stanford', 5, 1000, 'cartesian', 'umri', ('imagenet', 'stanford'), tag='stanford'),
    Entry('prostate_transfer_MD_univ', '53-54',
          'trained_models/umri/prostate/transfer_MD_cartesian/model_100.pth',
          'prostate', 5, 200, 'cartesian', 'umri', ('brain', 'knee', 'prostate'), tag='prostate'),
    Entry('cifar10_ind_cart_400', '56-58',
          'trained_models/umri/cifar10/cross_domain/checkpoints_cifar10_cartesian_samples_400/model_100.pth',
          'cifar10', 5, 1000, 'cartesian', 'ind'),
    Entry('cifar10_univ_crossdomain', '59-60',
          'trained_models/umri/universal/cross_domain/checkpoints_5_cartesian/model_200.pth',
          'cifar10', 5, 1000, 'cartesian', 'umri', ('cifar10', 'imagenet'), tag='cifar10'),
]


def dncn_predict(device):
    """DnCn：forward(im, k, mask)，输出 abs 后 clamp 到 [0, 1]（与 notebook 一致）。"""

    def predict(model, batch):
        return torch.abs(model(batch['im_input'].to(device), batch['k_input'].to(device),
                               batch['mask'].to(device))).clamp(0, 1)

    return predict


def build_model(entry, device):
    """按条目建模型并加载权重，返回 (model, predict_fn)。"""
    if entry.kind == 'ind':
        model = DnCn()
        predict = dncn_predict(device)
    elif entry.kind == 'umri':
        model = UDnCn(list(entry.anatomies))
        predict = umri_predict(device, entry.tag)
    else:
        raise ValueError(f'未知模型类型: {entry.kind}')
    model.to(device)
    load_ckpt(model, entry.ckpt, device, strict=True)
    return model, predict


if __name__ == '__main__':
    run_table(ENTRIES, build_model, 'universal_mri')
