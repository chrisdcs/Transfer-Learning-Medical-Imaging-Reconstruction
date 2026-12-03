"""迁移自 train_init.py / train_init_net.py：InitCNN 初始化网络训练。

- init（train_init.py）：单 acc=10，forward(k_und, mask)，loss 是 k-space 域
  complex_mse_loss，无 PSNR。
- init_net（train_init_net.py）：5 个 loader（acc 4/8/12/15/10）zip 在一起，
  每次 zip 迭代做 5 次 forward、loss 相加后单次 backward。
  ZippedBatchesLoader 把 zip 的 tuple 作为一个 batch 交给 step_fn，
  与旧脚本"单次 backward"语义一致（和 univ_sampling 的逐个 backward 不同）。

默认超参与原脚本相同：brain, batch=2, lr=1e-3, StepLR(step_size=1, gamma=0.7),
n_epoch=100，checkpoint 为裸 state_dict（model_<epoch>.pt）。
"""
import torch
from torch.utils.data import DataLoader

from training.config import TrainConfig
from utils.dataset import AnatomyDataset, collate_dict
from training.trainer import run_epoch_training
from utils.general import init_seeds
from utils.model import InitCNN, complex_mse_loss

from .. import register


class ZippedBatchesLoader:
    """把多个 loader zip，每个 tuple 作为一个 batch（键 'batches'）。

    与 ZippedTaggedLoader 的区别：不打平，整 tuple 交给 step_fn，
    step_fn 内部对所有子 batch 做一次 forward、loss 相加，
    由 trainer 单次 backward——对应旧 train_init_net.py 的语义。
    __iter__ 每次返回新生成器，每个 epoch 每个 loader 重新 shuffle。
    """

    def __init__(self, loaders):
        self.loaders = loaders

    def __iter__(self):
        for batches in zip(*self.loaders):
            yield {'batches': list(batches)}


def make_init_step(device):
    """train_init.py 的单 batch 步骤：k-space 域 complex_mse_loss，无 PSNR。"""

    def step(model, batch, phase):
        k = batch['k_input'].to(device)
        mask = batch['mask'].to(device)
        k_gnd = batch['k_gnd'].to(device)

        out = model(k, mask)
        loss = complex_mse_loss(out, k_gnd)
        return loss, None

    return step


def make_init_net_step(device):
    """train_init_net.py 的单 zip 迭代步骤：5 次 forward，loss 相加，单次 backward。"""

    def step(model, batch, phase):
        loss = 0
        for b in batch['batches']:
            k = b['k_input'].to(device)
            mask = b['mask'].to(device)
            k_gnd = b['k_gnd'].to(device)
            loss = loss + complex_mse_loss(model(k, mask), k_gnd)
        return loss, None

    return step


def _build(anatomy, accs, n_samples, batch_size):
    loaders = [
        DataLoader(
            AnatomyDataset(f'data/{anatomy}/{anatomy}_singlecoil_train.mat',
                           acc=acc, n=n_samples),
            batch_size=batch_size, shuffle=True, collate_fn=collate_dict)
        for acc in accs
    ]
    return loaders


@register('init')
def run_single(anatomy='brain', acc=10, n_samples=400, n_epoch=100,
               batch_size=2, lr=1e-3, seed=0, device=None):
    """train_init.py 迁移版：单 acc 训练。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = InitCNN()
    loaders = _build(anatomy, [acc], n_samples, batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)

    cfg = TrainConfig(save_dir=f"trained_models/lda/{anatomy}/initNet_{acc}",
                      n_epoch=n_epoch, batch_size=batch_size, lr=lr, gamma=0.7)
    return run_epoch_training(model, loaders[0], optimizer, scheduler, cfg,
                              make_init_step(device), device=device,
                              plain_ckpt=True,
                              plain_name_fmt="model_{epoch}.pt")


@register('init_net')
def run_multi(anatomy='brain', accs=(4, 8, 12, 15, 10), n_samples=200,
              n_epoch=100, batch_size=2, lr=1e-3, seed=0, device=None):
    """train_init_net.py 迁移版：5 个 acc 联合训练。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = InitCNN()
    loader = ZippedBatchesLoader(_build(anatomy, accs, n_samples, batch_size))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)

    cfg = TrainConfig(save_dir=f"trained_models/lda/{anatomy}/initNet",
                      n_epoch=n_epoch, batch_size=batch_size, lr=lr, gamma=0.7)
    return run_epoch_training(model, loader, optimizer, scheduler, cfg,
                              make_init_net_step(device), device=device,
                              plain_ckpt=True,
                              plain_name_fmt="model_{epoch}.pt")
