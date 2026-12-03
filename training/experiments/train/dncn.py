"""迁移自 train_DnCn.py：DnCNN 基线（跨解剖/采样率/数据集/域）。

与原脚本的差异:
- Dataset 换成 utils.dataset 的 dict 版（dict 返回）
- 训练循环换成 run_epoch_training（纯 epoch，无 phase），shuffle=False 保留
mode 做成显式参数。默认超参与原脚本相同：acc=5, cartesian, batch=1,
lr=1e-4, StepLR(step_size=10, gamma=0.95), n_epoch=100,
checkpoint 为裸 state_dict（model_<epoch>.pth）。
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from torch.utils.data import DataLoader

from training.config import TrainConfig
from utils.dataset import (
    AnatomyDataset, UniversalSamplingDataset, collate_dict)
from training.trainer import run_epoch_training
from utils.general import init_seeds
from utils.UMRI_model import DnCNN

from .. import register


def make_dncn_step(device):
    """train_DnCn.py 的单 batch 步骤：abs().clamp(0,1)，无 tag。"""

    def step(model, batch, phase):
        im = batch['im_input'].to(device)
        k = batch['k_input'].to(device)
        mask = batch['mask'].to(device)
        gnd = torch.abs(batch['img_gnd'].to(device))

        out = torch.abs(model(im, k, mask)).clamp(0, 1)
        loss = torch.sum(torch.square(out - gnd))

        psnr_vals = [
            psnr(out[j].squeeze().cpu().detach().numpy(),
                 gnd[j].squeeze().cpu().detach().numpy(), data_range=1)
            for j in range(out.shape[0])
        ]
        return loss, float(np.mean(psnr_vals))

    return step


def run(mode='domain', acc=5, mask='cartesian',
        n_epoch=100, batch_size=1, lr=1e-4, seed=0, device=None):
    """构建模型/数据/优化器并跑纯 epoch 训练循环，返回 (model, history)。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DnCNN()

    if mode == 'anatomy':
        dataset = AnatomyDataset('data/prostate/prostate_singlecoil_train.mat',
                                 acc=acc, n=40, mask_type=mask)
        save_dir = f"trained_models/umri/prostate/cross_anatomy/checkpoints_{acc}_{mask}_samples_40"
    elif mode == 'sampling':
        dataset = UniversalSamplingDataset('data/brain/brain_singlecoil_train.mat',
                                           [10, 5, 3.33], mask_type=mask)
        save_dir = f"trained_models/umri/10/cross_sampling/checkpoints_10_{mask}_samples_100"
    elif mode == 'dataset':
        dataset = AnatomyDataset('data/stanford/stanford_singlecoil_train.mat',
                                 acc=acc, n=100, mask_type=mask)
        save_dir = f"trained_models/umri/stanford/cross_dataset/checkpoints_stanford_{mask}_samples_100"
    elif mode == 'domain':
        dataset = AnatomyDataset('data/cifar10/cifar10_singlecoil_train.mat',
                                 acc=acc, n=400, mask_type=mask)
        save_dir = f"trained_models/umri/cifar10/cross_domain/checkpoints_cifar10_{mask}_samples_400"
    else:
        raise ValueError(f"mode 只支持 anatomy/sampling/dataset/domain，收到 {mode!r}")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.95)

    cfg = TrainConfig(save_dir=save_dir, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=0.95, lr_step_size=10)
    return run_epoch_training(model, loader, optimizer, scheduler, cfg,
                              make_dncn_step(device), device=device,
                              plain_ckpt=True)


@register('dncn')
def main():
    run()
