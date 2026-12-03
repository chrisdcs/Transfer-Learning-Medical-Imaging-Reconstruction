"""迁移自 train_UNet.py：ComplexUNet 基线（跨解剖/采样率/数据集/域）。

与原脚本的差异:
- Dataset 换成 utils.dataset 的 dict 版（dict 返回）；forward 不用 tag，不受影响
- 训练循环换成 run_epoch_training（纯 epoch，无 phase）
mode 做成显式参数。默认超参与原脚本相同：acc=5, cartesian, batch=1,
lr=1e-4, StepLR(step_size=10, gamma=0.9), n_epoch=200。
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from torch.utils.data import DataLoader

from training.config import TrainConfig
from utils.dataset import UniversalDataset, UniversalSamplingDataset, collate_dict
from training.trainer import run_epoch_training
from utils.general import init_seeds
from utils.UNet_model import ComplexUNet

from .. import register


def make_unet_step(device):
    """train_UNet.py 的单 batch 步骤：forward 不用 tag，输出 abs（无 clamp）。"""

    def step(model, batch, phase):
        im = batch['im_input'].to(device)
        k = batch['k_input'].to(device)
        mask = batch['mask'].to(device)
        gnd = torch.abs(batch['img_gnd'].to(device))

        out = torch.abs(model(im, k, mask))
        loss = torch.sum(torch.square(out - gnd))

        psnr_vals = [
            psnr(np.abs(out[j].squeeze().cpu().detach().numpy()),
                 gnd[j].squeeze().cpu().detach().numpy(), data_range=1)
            for j in range(out.shape[0])
        ]
        return loss, float(np.mean(psnr_vals))

    return step


def run(mode='domain', acc=5, mask='cartesian', n_per=400,
        n_epoch=200, batch_size=1, lr=1e-4, seed=0, device=None):
    """构建模型/数据/优化器并跑纯 epoch 训练循环，返回 (model, history)。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = ComplexUNet()

    if mode == 'anatomy':
        dataset = UniversalDataset(['data/brain/brain_singlecoil_train.mat',
                                    'data/knee/knee_singlecoil_train.mat'],
                                   acc=acc, n=n_per, mask_type=mask)
        save_dir = f"trained_models/unet/universal/cross_anatomy/checkpoints_{acc}_{mask}"
    elif mode == 'sampling':
        dataset = UniversalSamplingDataset('data/brain/brain_singlecoil_train.mat',
                                           [10, 5, 3.33], mask_type=mask)
        save_dir = f"trained_models/unet/universal/cross_sampling/checkpoints_brain_{mask}"
    elif mode == 'dataset':
        dataset = UniversalDataset(['data/imagenet/imagenet_singlecoil_train.mat'],
                                   acc=acc, n=800, mask_type=mask)
        save_dir = f"trained_models/unet/universal/cross_dataset/checkpoints_imagenet_{mask}"
    elif mode == 'domain':
        anatomies = ['imagenet', 'cifar10']
        files = [f'data/{a}/{a}_singlecoil_train.mat' for a in anatomies]
        dataset = UniversalDataset(files, acc=acc, n=n_per, mask_type=mask)
        save_dir = f"trained_models/unet/universal/cross_domain/checkpoints_{acc}_{mask}"
    else:
        raise ValueError(f"mode 只支持 anatomy/sampling/dataset/domain，收到 {mode!r}")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)

    cfg = TrainConfig(save_dir=save_dir, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=0.9, lr_step_size=10)
    return run_epoch_training(model, loader, optimizer, scheduler, cfg,
                              make_unet_step(device), device=device)


@register('unet')
def main():
    run()
