"""迁移自 train_univ_init_weights.py：用 Independent 模型权重均值初始化 UniversalLDA。

initialization 语义：
- ImgNet（共享层 g）的 4 组卷积 = 各 Independent checkpoint 对应权重的平均
- h_dict[name]（各解剖/采样率专属层 h）= 对应 Independent checkpoint 的第 1 层卷积权重

旧脚本 mode='mode' 是占位符（会直接崩），domain 模式缺 params 加载也跑不了；
这里只实现能跑的 anatomy / sampling / dataset 三个模式，mode 作为显式参数。
默认超参与原脚本相同：acc=5, cartesian, batch=1, lr=1e-4, gamma=0.5,
n_phase=15, n_epoch=50。
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from torch.utils.data import DataLoader

from training.config import TrainConfig
from utils.dataset import UniversalDataset, UniversalSamplingDataset, collate_dict
from training.trainer import run_phase_training
from utils.general import init_seeds
from utils.model import UniversalLDA

from .. import register


def init_weights_from_independent(model, params, names):
    """用 Independent checkpoint 初始化 UniversalLDA。

    params: {name: Independent state_dict}
    - 共享层 g (ImgNet) 4 组卷积取各 checkpoint 的平均
    - 专属层 h (h_dict[name]) 取对应 checkpoint 第 1 层卷积
    """
    for i in range(4):
        for conv in ('Rconvs', 'RconvsT', 'Iconvs', 'IconvsT'):
            for part in ('weight', 'bias'):
                key = f'ImgNet.{conv}.{i}.{part}'
                stacked = torch.stack([params[name][key] for name in names])
                getattr(getattr(model.ImgNet, conv)[i], part).data = torch.mean(stacked, dim=0)

    for name in names:
        for conv, single in (('Rconvs', 'Rconv'), ('Iconvs', 'Iconv'),
                             ('RconvsT', 'RconvT'), ('IconvsT', 'IconvT')):
            for part in ('weight', 'bias'):
                src = params[name][f'ImgNet.{conv}.1.{part}']
                getattr(getattr(model.h_dict[name], single), part).data = src


def make_univ_step(device):
    """单 batch 步骤：tag 是解剖名(str)或采样率(number)。

    采样率 tag 转换复现旧脚本逻辑：3.33 -> '3'，其余 number -> str(number)。
    """

    def step(model, batch, phase):
        im = batch['im_input'].to(device)
        k = batch['k_input'].to(device)
        mask = batch['mask'].to(device)
        gnd = torch.abs(batch['img_gnd'].to(device))

        tag = batch['tag'][0]
        if isinstance(tag, (int, float, np.integer, np.floating)):
            tag = '3' if float(tag) == 3.33 else str(tag)

        out = torch.abs(model(im, k, mask, tag)[-1]).clamp(0, 1)
        loss = torch.sum(torch.square(out - gnd))

        psnr_vals = [
            psnr(out[j].squeeze().cpu().detach().numpy(),
                 gnd[j].squeeze().cpu().detach().numpy(), data_range=1)
            for j in range(out.shape[0])
        ]
        return loss, float(np.mean(psnr_vals))

    return step


def run(mode='anatomy', acc=5, mask='cartesian', n_per=400,
        n_phase=15, n_epoch=50, batch_size=1, lr=1e-4, gamma=0.5,
        seed=0, device=None, ckpt_paths=None):
    """构建模型/数据/优化器，先做 init 初始化，再跑统一训练循环。

    ckpt_paths: {name: Independent checkpoint 路径}，默认按旧脚本的路径规则推导。
    """
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if mode == 'anatomy':
        anatomies = ['brain', 'knee']
        files = [f'data/{a}/{a}_singlecoil_train.mat' for a in anatomies]
        dataset = UniversalDataset(files, acc=acc, n=n_per, mask_type=mask)
        save_dir = f"trained_models/lda/universal_init_weights/checkpoints_{acc}_sampling_{mask}_start_3"
        default_ckpts = {a: f'trained_models/lda/{a}/checkpoints_{acc}_sampling_{mask}/checkpoint.pth'
                         for a in anatomies}
    elif mode == 'sampling':
        anatomies = ['10', '5', '3']
        file = 'data/brain/brain_singlecoil_train.mat'
        dataset = UniversalSamplingDataset(file, [10, 5, 3.33], mask_type=mask)
        rate_map = {'10': '10', '5': '5', '3': '3.33'}
        default_ckpts = {a: f'trained_models/lda/brain/cross_sampling/checkpoints_{rate_map[a]}_{mask}_phase_15_samples_300/checkpoint.pth'
                         for a in anatomies}
        save_dir = f"trained_models/lda/universal/cross_sampling/checkpoints_brain_{mask}"
    elif mode == 'dataset':
        anatomies = ['imagenet']
        file = 'data/imagenet/imagenet_singlecoil_train.mat'
        dataset = UniversalDataset([file], acc=acc, n=n_per, mask_type=mask)
        default_ckpts = {a: f'trained_models/lda/{a}/checkpoints_{acc}_sampling_{mask}_phase_15_samples_400/checkpoint.pth'
                         for a in anatomies}
        save_dir = f"trained_models/lda/universal_init_weights/cross_dataset/checkpoints_{acc}_{mask}"
    else:
        raise ValueError(f"mode 只支持 anatomy/sampling/dataset，收到 {mode!r}")

    ckpt_paths = ckpt_paths or default_ckpts
    model = UniversalLDA(n_block=n_phase, anatomies=anatomies, channel_num=16)
    params = {name: torch.load(path, map_location=device)
              for name, path in ckpt_paths.items()}
    init_weights_from_independent(model, params, anatomies)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=gamma)

    cfg = TrainConfig(save_dir=save_dir, n_phase=n_phase, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=gamma)
    return run_phase_training(model, loader, optimizer, scheduler, cfg,
                              make_univ_step(device), device=device)


@register('univ_init_weights')
def main():
    run()
