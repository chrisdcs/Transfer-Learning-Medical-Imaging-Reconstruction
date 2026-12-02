"""迁移自 transfer*.py：预训练模型在新域上微调（迁移学习）。

统一结构：加载预训练权重 ->（LDA 类）冻结源域层 -> 在目标域数据上训练。
各入口对应旧脚本:
- transfer_lda      <- transfer.py / transfer_init.py（UniversalLDA + add_anatomy）
- transfer_sampling <- transfer_sampling.py（跨采样率，目标率 '10' 已在模型里）
- transfer_split    <- transfer_split.py（配对增广：全视图 + 两个半 mask 视图）
- transfer_unet     <- transfer_UNet.py（ComplexUNet，全量微调）
- transfer_humus    <- transfer_HUMUS.py（HUMUSNet，全量微调，无 scheduler）
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from torch.utils.data import DataLoader

from training.config import TrainConfig
from training.trainer import run_epoch_training, run_phase_training
from utils.checkpoint import load_ckpt
from utils.dataset import AnatomyDataset, SplitDataset, collate_dict
from utils.general import init_seeds
from utils.humus_net import HUMUSNet
from utils.model import UniversalLDA
from utils.UNet_model import ComplexUNet

from . import register


def freeze_layers(model, frozen_names):
    """冻结源域专属层和共享 ImgNet（旧脚本的 freeze 逻辑）。"""
    for name, param in model.named_parameters():
        if any(a in name for a in frozen_names) or 'ImgNet' in name:
            param.requires_grad = False


def _psnr_list(out, gnd):
    return [
        psnr(np.abs(out[j].squeeze().cpu().detach().numpy()),
             gnd[j].squeeze().cpu().detach().numpy(), data_range=1)
        for j in range(out.shape[0])
    ]


def make_transfer_step(device, tag):
    """UniversalLDA 迁移的单 batch 步骤：tag 固定为目标域名。"""

    def step(model, batch, phase):
        im = batch['im_input'].to(device)
        k = batch['k_input'].to(device)
        mask = batch['mask'].to(device)
        gnd = torch.abs(batch['img_gnd'].to(device))

        out = torch.abs(model(im, k, mask, tag)[-1]).clamp(0, 1)
        loss = torch.sum(torch.square(out - gnd))
        return loss, float(np.mean(_psnr_list(out, gnd)))

    return step


def make_split_step(device, tag):
    """transfer_split.py 的配对增广步骤：全视图 + 两个半视图 + 一致性项。"""

    def step(model, batch, phase):
        im = batch['im_input'].to(device)
        k = batch['k_input'].to(device)
        mask = batch['mask'].to(device)
        gnd = torch.abs(batch['img_gnd'].to(device))

        out = torch.abs(model(im, k, mask, tag)[-1]).clamp(0, 1)
        out1 = torch.abs(model(batch['im_v1'].to(device), batch['k_v1'].to(device),
                               batch['mask_v1'].to(device), tag)[-1]).clamp(0, 1)
        out2 = torch.abs(model(batch['im_v2'].to(device), batch['k_v2'].to(device),
                               batch['mask_v2'].to(device), tag)[-1]).clamp(0, 1)

        loss = (torch.sum(torch.square(out - gnd))
                + 0.1 * torch.sum(torch.square(out1 - gnd))
                + 0.1 * torch.sum(torch.square(out2 - gnd))
                + 0.1 * torch.sum(torch.square(out1 - out2))
                + 0.1 * torch.sum(torch.square(out - out1))
                + 0.1 * torch.sum(torch.square(out - out2)))
        return loss, float(np.mean(_psnr_list(out, gnd)))

    return step


def run_lda(anatomies=('brain', 'knee'), target='prostate', acc=5, mask='cartesian',
            n_samples=100, ckpt_path=None, save_dir=None,
            n_phase=15, n_epoch=100, batch_size=2, lr=1e-4, gamma=0.5,
            seed=0, device=None):
    """transfer.py / transfer_init.py：UniversalLDA 跨解剖迁移。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = UniversalLDA(n_block=n_phase, anatomies=list(anatomies), channel_num=16)
    model.add_anatomy(target, 16)
    model.to(device)
    ckpt_path = ckpt_path or \
        f'universal_LDA/universal/checkpoints_{acc}_sampling_{mask}/checkpoint.pth'
    load_ckpt(model, ckpt_path, device, strict=False)
    freeze_layers(model, list(anatomies))

    dataset = AnatomyDataset(f'data/{target}/{target}_singlecoil_train.mat',
                             acc=acc, n=n_samples, mask_type=mask)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=gamma)

    save_dir = save_dir or \
        f"universal_LDA/{target}/checkpoints_transfer_{acc}_sampling_{mask}_samples_{n_samples}"
    cfg = TrainConfig(save_dir=save_dir, n_phase=n_phase, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=gamma)
    return run_phase_training(model, loader, optimizer, scheduler, cfg,
                              make_transfer_step(device, target), device=device)


@register('transfer_lda')
def main_lda():
    run_lda()


@register('transfer_sampling')
def main_sampling(ckpt_path='universal_LDA/universal/checkpoints_sampling_4_8_12_15/checkpoint.pth',
                  save_dir='universal_LDA/brain_sampling/checkpoints_universal_481215',
                  n_phase=15, n_epoch=100, batch_size=2, lr=1e-4, gamma=0.5,
                  seed=0, device=None):
    """transfer_sampling.py：跨采样率迁移（'10' 已在模型 anatomies 里）。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    rates = ['15', '4', '8', '10', '12']
    model = UniversalLDA(n_block=n_phase, anatomies=rates, channel_num=16)
    model.to(device)
    load_ckpt(model, ckpt_path, device, strict=False)
    freeze_layers(model, ['15'])

    dataset = AnatomyDataset('data/brain/brain_singlecoil_train.mat',
                             acc=10, n=400, mask_type='cartesian')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=gamma)

    cfg = TrainConfig(save_dir=save_dir, n_phase=n_phase, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=gamma)
    return run_phase_training(model, loader, optimizer, scheduler, cfg,
                              make_transfer_step(device, '10'), device=device)


@register('transfer_split')
def main_split(anatomies=('brain', 'knee'), target='prostate', acc=5,
               mask='cartesian', n_samples=100,
               ckpt_path='universal_LDA/universal_init_weights/checkpoints_5_cartesian_start_3/checkpoint.pth',
               n_phase=15, n_epoch=100, batch_size=2, lr=1e-4, gamma=0.5,
               seed=0, device=None):
    """transfer_split.py：split-init 迁移（半 k-space 配对增广）。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = UniversalLDA(n_block=n_phase, anatomies=list(anatomies), channel_num=16)
    model.add_anatomy(target, 16)
    model.to(device)
    load_ckpt(model, ckpt_path, device, strict=False)
    freeze_layers(model, list(anatomies))

    dataset = SplitDataset(f'data/{target}/{target}_singlecoil_train.mat',
                           acc=acc, n=n_samples, mask_type=mask)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=gamma)

    save_dir = (f"universal_LDA/{target}/checkpoints_transfer_{acc}_sampling"
                f"_{mask}_samples_{n_samples}_init_3_split")
    cfg = TrainConfig(save_dir=save_dir, n_phase=n_phase, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=gamma)
    return run_phase_training(model, loader, optimizer, scheduler, cfg,
                              make_split_step(device, target), device=device)


@register('transfer_unet')
def main_unet(anatomy='fastMRI', acc=5, mask='cartesian', n_samples=40,
              ckpt_path='UNet/universal/cross_dataset/checkpoints_imagenet_cartesian/checkpoint.pth',
              n_epoch=100, batch_size=1, lr=1e-5, seed=0, device=None):
    """transfer_UNet.py：ComplexUNet 全量微调。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = ComplexUNet()
    model.to(device)
    load_ckpt(model, ckpt_path, device)

    dataset = AnatomyDataset(f'data/{anatomy}/{anatomy}_singlecoil_train.mat',
                             acc=acc, n=n_samples, mask_type=mask)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)

    from training.experiments.unet import make_unet_step
    save_dir = f"UNet/{anatomy}/checkpoints_transfer_{acc}_sampling_{mask}_samples_{n_samples}"
    cfg = TrainConfig(save_dir=save_dir, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=0.9, lr_step_size=10)
    return run_epoch_training(model, loader, optimizer, scheduler, cfg,
                              make_unet_step(device), device=device)


@register('transfer_humus')
def main_humus(anatomy='fastMRI', acc=5, mask='cartesian', n_samples=40,
               ckpt_path='HUMUS_Net/universal/cross_dataset/checkpoints_imagenet_cartesian/checkpoint.pth',
               n_epoch=50, batch_size=2, lr=1e-5, seed=0, device=None):
    """transfer_HUMUS.py：HUMUSNet 全量微调（旧脚本无 scheduler，用 gamma=1 占位）。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = HUMUSNet()
    model.to(device)
    load_ckpt(model, ckpt_path, device)

    dataset = AnatomyDataset(f'data/{anatomy}/{anatomy}_singlecoil_train.mat',
                             acc=acc, n=n_samples, mask_type=mask)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=1.0)

    from training.experiments.humus import make_humus_step
    save_dir = f"HUMUS_Net/{anatomy}/checkpoints_transfer_{acc}_{mask}_samples_{n_samples}"
    cfg = TrainConfig(save_dir=save_dir, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=1.0)
    return run_epoch_training(model, loader, optimizer, scheduler, cfg,
                              make_humus_step(device), device=device)
