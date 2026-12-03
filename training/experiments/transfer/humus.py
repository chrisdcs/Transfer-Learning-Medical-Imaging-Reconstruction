"""迁移自 transfer_HUMUS.py：HUMUSNet 在 imagenet 预训练权重上全量微调。

训练循环和单 batch 步骤复用 train/humus.py。默认超参与旧脚本相同：
fastMRI, acc=5, cartesian, n=40, batch=2, lr=1e-5, 无 scheduler（gamma=1 占位）, n_epoch=50。
"""
import torch
from torch.utils.data import DataLoader

from training.config import TrainConfig
from training.trainer import run_epoch_training
from utils.checkpoint import load_ckpt
from utils.dataset import AnatomyDataset, collate_dict
from utils.general import init_seeds
from utils.humus_net import HUMUSNet

from .. import register


@register('transfer_humus')
def main_humus(anatomy='fastMRI', acc=5, mask='cartesian', n_samples=40,
               ckpt_path='trained_models/humus_net/universal/cross_dataset/checkpoints_imagenet_cartesian/checkpoint.pth',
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

    from training.experiments.train.humus import make_humus_step
    save_dir = f"trained_models/humus_net/{anatomy}/checkpoints_transfer_{acc}_{mask}_samples_{n_samples}"
    cfg = TrainConfig(save_dir=save_dir, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=1.0)
    return run_epoch_training(model, loader, optimizer, scheduler, cfg,
                              make_humus_step(device), device=device)
