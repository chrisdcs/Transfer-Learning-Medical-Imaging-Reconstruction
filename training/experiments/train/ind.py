"""迁移自 train_ind.py：单解剖 IndependentLDA 训练。

与原脚本的差异:
- Dataset 换成 utils.dataset.AnatomyDataset（返回 dict），行为与旧 anatomy_data 一致
- 训练循环换成 training.trainer.run_phase_training
默认超参与原 train_ind.py 相同：acc=5, cartesian, n=400, batch=2, lr=1e-4, gamma=0.7,
n_phase=15, n_epoch=50。
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from torch.utils.data import DataLoader

from training.config import TrainConfig
from utils.dataset import AnatomyDataset, collate_dict
from training.trainer import run_phase_training
from utils.general import init_seeds
from utils.model import IndependentLDA

from .. import register


def make_anatomy_step(device):
    """train_ind.py 的单 batch 步骤：forward -> abs().clamp(0,1) -> sum(square) loss + 逐样本 PSNR。"""

    def step(model, batch, phase):
        im = batch['im_input'].to(device)
        k = batch['k_input'].to(device)
        mask = batch['mask'].to(device)
        gnd = torch.abs(batch['img_gnd'].to(device))

        out = torch.abs(model(im, k, mask)[-1]).clamp(0, 1)
        loss = torch.sum(torch.square(out - gnd))

        psnr_vals = [
            psnr(out[j].squeeze().cpu().detach().numpy(),
                 gnd[j].squeeze().cpu().detach().numpy(), data_range=1)
            for j in range(out.shape[0])
        ]
        return loss, float(np.mean(psnr_vals))

    return step


def run(anatomy='cifar10', acc=5, mask='cartesian', n_samples=400,
        n_phase=15, n_epoch=50, batch_size=2, lr=1e-4, gamma=0.7,
        seed=0, device=None):
    """构建模型/数据/优化器并跑统一训练循环，返回 (model, history)。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = IndependentLDA(n_block=n_phase, channel_num=16)
    dataset = AnatomyDataset(f'data/{anatomy}/{anatomy}_singlecoil_train.mat',
                             acc=acc, n=n_samples, mask_type=mask)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=gamma)

    save_dir = (f"trained_models/lda/{anatomy}/checkpoints_{acc}_sampling_{mask}"
                f"_phase_{n_phase}_samples_{n_samples}")
    cfg = TrainConfig(save_dir=save_dir, n_phase=n_phase, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=gamma)
    return run_phase_training(model, loader, optimizer, scheduler, cfg,
                              make_anatomy_step(device), device=device)


@register('ind')
def main():
    run()
