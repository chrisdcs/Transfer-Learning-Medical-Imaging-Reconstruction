"""迁移自 Meta.ipynb：Meta 各 checkpoint 在测试集上的评估。

notebook 里每段都是"建模型 → 加载 checkpoint → 逐切片算 PSNR/SSIM"，
这里按 cell 顺序列成一张表（ENTRIES），一个脚本跑完，结果写到 results/。
跑表 / 写文件的流程在 eval/experiments/common.py。

跳过的 cell:
- 1-4: import、notebook 内自定义的 Meta 类（与 utils.model.Meta 逐行相同）、Meta 训练 / 验证集切分
- 5-6: brain + knee 的 Meta 训练
- 10: 重复打印 cell 9 的均值（保存的输出和 cell 9 自己的对不上，是另一次运行留下的）
- 12-14、21-24、27-30: 迁移微调（cardiac radial / fastMRI / stanford），训练类
- 17-18: prostate 按 cartesian 迁移微调（存到 prostate/cartesian_5_samples_40/transfer，
  后面的评估并没有用到它），训练类
- 25: del model
- 26: 用 tag='4' 在 brain acc=4 上评估，但不加载任何 checkpoint，且 model 已在 cell 25 被 del；
  保存的输出（34.44 / 0.929）来自另一次运行，无法按 notebook 复现
- 31、35: 建了没被用到的 fastMRI 测试集 / 重新 import

与 notebook 的差异 / 需要注意:
- knee 那条 notebook 用的是 radial mask（cell 9），而 checkpoint 是 cartesian 训练的；照搬
- cardiac 那条 notebook 评估的是 cell 14 迁移训练后留在内存里的模型（没有显式加载），
  这里改为加载训练循环在同一状态存下的 checkpoint_15.pth
- prostate 那条 notebook 加载的 radial_5/transfer/checkpoint.pth 不是本 notebook 训练出来的
  （cell 17-18 训练的是 cartesian），这里照 notebook 的路径写，本地没有这个文件
- 模型统一用 utils.model.Meta（= MetaWeightedLDA），notebook 前半段用的是 cell 2 里自定义的同名类，两者代码相同
- 所有条目都不调 set_PhaseNo，用模型默认的 phase 15（与 checkpoint 的 phase 一致）

用法:
    python -m eval.experiments.meta                 # 全部
    python -m eval.experiments.meta --only brain    # 只跑名字含 brain 的条目
    python -m eval.experiments.meta --limit 20      # 每条只评估前 20 个切片（快速检查）
"""
from eval.evaluate import lda_predict
from eval.experiments.common import Entry, run_table
from utils.checkpoint import load_ckpt
from utils.model import Meta

N_PHASE = 15

# 全部是 Meta（utils.model.MetaWeightedLDA）。anatomies: 构造参数；tag: 前向用的解剖名
ENTRIES = [
    Entry('brain_meta_cart', '7-8',
          'trained_models/meta/universal/cartesian_5/checkpoint.pth',
          'brain', 5, 200, 'cartesian', 'meta', ('brain', 'knee'), tag='brain'),
    # notebook cell 9 的测试集用的是 radial mask，而 checkpoint 是 cartesian 训练的；照搬
    Entry('knee_meta_radial_mask', '9',
          'trained_models/meta/universal/cartesian_5/checkpoint.pth',
          'knee', 5, 200, 'radial', 'meta', ('brain', 'knee'), tag='knee'),
    # notebook 评估的是 cell 14 迁移训练后留在内存里的模型（phase 15、最后一个 epoch），
    # 这里改为加载训练循环在同一状态存下的 checkpoint_15.pth
    Entry('cardiac_meta_transfer_radial', '14-16',
          'trained_models/meta/cardiac/radial_5/transfer/checkpoint_15.pth',
          'cardiac', 5, 200, 'radial', 'meta', ('brain', 'knee'), add_anatomy='cardiac', tag='cardiac'),
    # cell 17-18 按 cartesian 训练并存到 prostate/cartesian_5_samples_40/transfer，
    # cell 19 加载的却是 prostate/radial_5/transfer/checkpoint.pth（不是本 notebook 训练出来的），照搬。
    # 此时的模型是 brain + knee + add_anatomy(cardiac)（cell 12）+ add_anatomy(prostate)（cell 17），共 4 个解剖
    Entry('prostate_meta_transfer_radial', '19-20',
          'trained_models/meta/prostate/radial_5/transfer/checkpoint.pth',
          'prostate', 5, 200, 'radial', 'meta', ('brain', 'knee', 'cardiac', 'prostate'), tag='prostate'),
    Entry('stanford_meta_transfer_cart', '32-34',
          'trained_models/meta/stanford/cartesian_5_cross_dataset_transfer/checkpoint_15.pth',
          'stanford', 5, 1000, 'cartesian', 'meta', ('imagenet', 'stanford'), tag='stanford'),
    Entry('cifar10_meta_crossdomain', '36-37',
          'trained_models/meta/universal/cross_domain/checkpoints_5_cartesian/checkpoint_15.pth',
          'cifar10', 5, 200, 'cartesian', 'meta', ('imagenet', 'cifar10'), tag='cifar10'),
]


def build_model(entry, device):
    """按条目建模型并加载权重，返回 (model, predict_fn)。"""
    model = Meta(anatomies=list(entry.anatomies), channel_num=16, n_block=N_PHASE)
    if entry.add_anatomy:
        model.add_anatomy(entry.add_anatomy)
    predict = lda_predict(device, entry.tag)
    model.to(device)
    load_ckpt(model, entry.ckpt, device, strict=True)
    return model, predict


if __name__ == '__main__':
    run_table(ENTRIES, build_model, 'meta')
