"""迁移自 HUMUS-Net.ipynb：HUMUSNet 的 cross-sampling / 迁移 / 跨域 checkpoint 在测试集上的评估。

notebook 里每段都是"建模型 → 加载 checkpoint → 逐切片算 PSNR/SSIM"，
这里按 cell 顺序列成一张表（ENTRIES），一个脚本跑完，结果写到 results/。
跑表 / 写文件的流程在 eval/experiments/common.py。

跳过的 cell:
- 1、3: import
- 2: brain + knee 的 universal 训练（没有存 checkpoint）

与 notebook 的差异 / 需要注意:
- notebook 只有 cell 4、21 调了 model.eval()；cell 10 / 13 / 16 / 19 加载迁移 checkpoint 后没调，
  HUMUSBlock 里的 DropPath（drop_path_rate=0.1）在 train 模式下会随机丢残差分支。
  这里统一用 eval 模式，这四条和 notebook 保存的数会有出入
- brain / knee 那两条的 checkpoint 路径按 notebook 原样写（universal/checkpoints_brain_cross_sampling_cartesian），
  本地只有名字不同的 universal/cross_sampling/checkpoints_brain_cartesian
- 后处理照 notebook 原样：只取 abs，不 clamp 到 [0, 1]
- fastMRI / stanford 两条的 checkpoint 名里没有 acc（checkpoints_transfer_cartesian_samples_100），
  和 cardiac / prostate 的命名不一样；按 notebook 原样

用法:
    python -m eval.experiments.humus_net                 # 全部
    python -m eval.experiments.humus_net --only brain    # 只跑名字含 brain 的条目
    python -m eval.experiments.humus_net --limit 20      # 每条只评估前 20 个切片（快速检查）
"""
from eval.evaluate import humus_predict
from eval.experiments.common import Entry, run_table
from utils.checkpoint import load_ckpt
from utils.humus_net import HUMUSNet

# 全部是 HUMUSNet，kind 统一记为 'humus'
ENTRIES = [
    Entry('brain_humus_cross_sampling_cart', '4-6',
          'trained_models/humus_net/universal/checkpoints_brain_cross_sampling_cartesian/checkpoint.pth',
          'brain', 5, 200, 'cartesian', 'humus'),
    Entry('knee_humus_cross_sampling_cart', '7-8',
          'trained_models/humus_net/universal/checkpoints_brain_cross_sampling_cartesian/checkpoint.pth',
          'knee', 5, 200, 'cartesian', 'humus'),
    # notebook cell 10 没调 model.eval()
    Entry('cardiac_humus_transfer_cart', '9-11',
          'trained_models/humus_net/cardiac/checkpoints_transfer_5_sampling_cartesian_samples_100/checkpoint.pth',
          'cardiac', 5, 200, 'cartesian', 'humus'),
    # notebook cell 13 没调 model.eval()
    Entry('prostate_humus_transfer_cart', '12-14',
          'trained_models/humus_net/prostate/checkpoints_transfer_5_sampling_cartesian_samples_100/checkpoint.pth',
          'prostate', 5, 200, 'cartesian', 'humus'),
    # notebook cell 16 没调 model.eval()
    Entry('fastMRI_humus_transfer_cart', '15-17',
          'trained_models/humus_net/fastMRI/checkpoints_transfer_cartesian_samples_100/checkpoint.pth',
          'fastMRI', 5, 1000, 'cartesian', 'humus'),
    # notebook cell 19 没调 model.eval()
    Entry('stanford_humus_transfer_cart', '18-20',
          'trained_models/humus_net/stanford/checkpoints_transfer_cartesian_samples_100/checkpoint.pth',
          'stanford', 5, 1000, 'cartesian', 'humus'),
    Entry('cifar10_humus_crossdomain', '21-23',
          'trained_models/humus_net/universal/cross_domain/checkpoints_5_cartesian/checkpoint.pth',
          'cifar10', 5, 200, 'cartesian', 'humus'),
]


def build_model(entry, device):
    """按条目建模型并加载权重，返回 (model, predict_fn)。"""
    model = HUMUSNet()
    predict = humus_predict(device)
    model.to(device)
    load_ckpt(model, entry.ckpt, device, strict=True)
    return model, predict


if __name__ == '__main__':
    run_table(ENTRIES, build_model, 'humus_net')
