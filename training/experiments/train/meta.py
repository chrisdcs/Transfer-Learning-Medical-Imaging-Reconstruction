"""迁移自 train_Meta.py：MetaWeightedLDA 双层优化训练。

语义：主参数（net_optim）在 train batch 上内层更新 3 步，h_dict 参数
（w_optim）在 val batch 上更新 1 步（meta step）。
这个结构不符合 run_phase_training 的单 optimizer 契约，所以循环直接写在这里，
checkpoint 复用 utils.checkpoint。

数据：anatomy 模式用 Meta 切分文件（train 前 300 张 / val 后 100 张，
由旧脚本的数据准备段生成，已存在）；domain 模式用 imagenet/cifar10 常规文件。
默认超参与原脚本相同：acc=5, cartesian, batch=1, lr=1e-4, n_phase=15, n_epoch=20,
StepLR(step_size=10, gamma=0.5/0.7) 每个 phase step。
"""
import os

import numpy as np
import scipy.io as scio
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from torch.utils.data import DataLoader

from training.config import TrainConfig
from utils.checkpoint import save_training_state
from utils.dataset import (
    UniversalDataset, UniversalSamplingDataset, collate_dict)
from utils.general import init_seeds
from utils.model import MetaWeightedLDA

from .. import register


def ensure_meta_split(anatomy):
    """复现旧脚本的数据准备：把 train.mat 切成 Meta train(300)/val(100)。"""
    train_meta = f'./data/{anatomy}/Meta_{anatomy}_singlecoil_train.mat'
    val_meta = f'./data/{anatomy}/Meta_{anatomy}_singlecoil_val.mat'
    if os.path.exists(train_meta) and os.path.exists(val_meta):
        return
    data = scio.loadmat(f'./data/{anatomy}/{anatomy}_singlecoil_train.mat')
    scio.savemat(train_meta, {'images': data['images'][:300],
                              'k_space': data['k_space'][:300]})
    scio.savemat(val_meta, {'images': data['images'][300:400],
                            'k_space': data['k_space'][300:400]})


def _convert_tag(tag):
    """旧脚本的 tag 转换：tensor 采样率 -> str（3.33 -> '3'）。"""
    if isinstance(tag, (int, float, np.integer, np.floating)):
        return '3' if float(tag) == 3.33 else str(tag)
    return tag


def _recon_step(model, optimizer, batch, device):
    """单步重建：forward -> abs().clamp(0,1) -> sum(square) loss -> backward/step。"""
    im = batch['im_input'].to(device)
    k = batch['k_input'].to(device)
    mask = batch['mask'].to(device)
    gnd = torch.abs(batch['img_gnd'].to(device))

    optimizer.zero_grad()
    out = torch.abs(model(im, k, mask, _convert_tag(batch['tag'][0]))[-1]).clamp(0, 1)
    loss = torch.sum(torch.square(out - gnd))
    loss.backward()
    optimizer.step()
    return loss, out, gnd


def run(mode='domain', acc=5, mask='cartesian', n_train=400, n_val=100,
        n_phase=15, n_epoch=20, batch_size=1, lr=1e-4, seed=0, device=None):
    """构建模型/数据/双优化器并跑双层优化循环，返回 (model, history)。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if mode == 'anatomy':
        for a in ('brain', 'knee'):
            ensure_meta_split(a)
        anatomies = ['brain', 'knee']
        train_files = [f'data/{a}/Meta_{a}_singlecoil_train.mat' for a in anatomies]
        val_files = [f'data/{a}/Meta_{a}_singlecoil_val.mat' for a in anatomies]
        train_dataset = UniversalDataset(train_files, acc=acc, n=n_train, mask_type=mask)
        val_dataset = UniversalDataset(val_files, acc=acc, n=n_val, mask_type=mask)
        save_dir = f"trained_models/meta/universal/cross_anatomy/checkpoints_{acc}_{mask}"
    elif mode == 'sampling':
        anatomies = ['10', '5', '3']
        ensure_meta_split('brain')
        train_dataset = UniversalSamplingDataset(
            'data/brain/Meta_brain_singlecoil_train.mat', [10, 5, 3.33], mask_type=mask)
        val_dataset = UniversalSamplingDataset(
            'data/brain/Meta_brain_singlecoil_val.mat', [10, 5, 3.33], mask_type=mask)
        save_dir = f"trained_models/meta/universal/cross_sampling/checkpoints_brain_{mask}"
    elif mode == 'dataset':
        anatomies = ['imagenet']
        file = 'data/imagenet/imagenet_singlecoil_train.mat'
        train_dataset = UniversalDataset([file], acc=acc, n=800, mask_type=mask)
        val_dataset = UniversalDataset([file], acc=acc, n=100, mask_type=mask)
        save_dir = f"trained_models/meta/universal/cross_dataset/imagenet_{mask}_{acc}"
    elif mode == 'domain':
        anatomies = ['imagenet', 'cifar10']
        files = [f'data/{a}/{a}_singlecoil_train.mat' for a in anatomies]
        train_dataset = UniversalDataset(files, acc=acc, n=n_train, mask_type=mask)
        val_dataset = UniversalDataset(files, acc=acc, n=n_val, mask_type=mask)
        save_dir = f"trained_models/meta/universal/cross_domain/checkpoints_{acc}_{mask}"
    else:
        raise ValueError(f"mode 只支持 anatomy/sampling/dataset/domain，收到 {mode!r}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_dict)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_dict)
    val_iter = iter(val_loader)

    model = MetaWeightedLDA(anatomies=anatomies, channel_num=16, n_block=n_phase)
    model.to(device)

    h_params = [p for n, p in model.named_parameters() if n.startswith('h_dict')]
    main_params = [p for n, p in model.named_parameters() if not n.startswith('h_dict')]
    net_optim = torch.optim.Adam(main_params, lr=lr)
    w_optim = torch.optim.Adam(h_params, lr=lr)
    scheduler_net = torch.optim.lr_scheduler.StepLR(net_optim, step_size=10, gamma=0.5)
    scheduler_w = torch.optim.lr_scheduler.StepLR(w_optim, step_size=10, gamma=0.7)

    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, 'checkpoint.pth')

    all_losses, all_psnrs = [], []
    for phase in range(3, n_phase + 1, 2):
        model.set_PhaseNo(phase)
        for epoch in range(1, n_epoch + 1):
            losses, psnrs = [], []
            for batch in train_loader:
                # 内层：主参数在 train batch 上更新 3 步
                for _ in range(3):
                    loss, _, _ = _recon_step(model, net_optim, batch, device)
                    losses.append(float(loss.detach()))
                    all_losses.append(float(loss.detach()))

                # meta step：h_dict 参数在 val batch 上更新 1 步
                try:
                    val_batch = next(val_iter)
                except StopIteration:
                    val_iter = iter(val_loader)
                    val_batch = next(val_iter)
                loss, out, gnd = _recon_step(model, w_optim, val_batch, device)
                losses.append(float(loss.detach()))
                all_losses.append(float(loss.detach()))

                vals = [
                    psnr(np.abs(out[j].squeeze().cpu().detach().numpy()),
                         gnd[j].squeeze().cpu().detach().numpy(), data_range=1)
                    for j in range(out.shape[0])
                ]
                psnrs.extend(vals)
                all_psnrs.extend(vals)

            print(f"[Phase {phase:02d}] [Epoch {epoch:02d}/{n_epoch}] "
                  f"Loss {np.mean(losses):.4f}  PSNR {np.mean(psnrs):.4f}")

            if epoch % 10 == 0:
                save_training_state(
                    ckpt_path, model, net_optim, scheduler_net, phase, epoch,
                    extra={'w_optim': w_optim.state_dict(),
                           'scheduler_w': scheduler_w.state_dict()})

        scheduler_net.step()
        scheduler_w.step()
        save_training_state(
            os.path.join(save_dir, f'checkpoint_{phase}.pth'),
            model, net_optim, scheduler_net, phase, n_epoch,
            extra={'w_optim': w_optim.state_dict(),
                   'scheduler_w': scheduler_w.state_dict()})

    return model, {'loss': all_losses, 'psnr': all_psnrs}


@register('meta')
def main():
    run()
