"""迁移自 train_univ_sampling.py：UniversalLDA 跨采样率训练。

旧脚本是 4 个 loader zip 在一起、每次 zip 迭代连续做 4 次 forward/backward/step。
这里保留同样的语义：ZippedTaggedLoader 把 4 个 loader zip 后打平，
每个 batch 打上对应采样率 tag（str，如 '4'），统一交给 trainer 逐 batch 训练。
默认超参与原 train_univ_sampling.py 相同：brain, acc 4/8/12/15, batch=4,
lr=1e-4, gamma=0.8, n_phase=15, n_epoch=100。
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from torch.utils.data import DataLoader

from training.config import TrainConfig
from utils.dataset import AnatomyDataset, collate_dict
from training.trainer import run_phase_training
from utils.general import init_seeds
from utils.model import UniversalLDA

from .. import register


class ZippedTaggedLoader:
    """把多个 loader zip 后打平，每个 batch 附加采样率 tag。

    __iter__ 每次返回新生成器，和旧脚本每个 epoch 重新 zip(...) 语义一致：
    每个 epoch 每个 loader 重新 shuffle。
    """

    def __init__(self, loaders, tags):
        assert len(loaders) == len(tags)
        self.loaders = loaders
        self.tags = tags

    def __iter__(self):
        for batches in zip(*self.loaders):
            for batch, tag in zip(batches, self.tags):
                batch = dict(batch)
                batch['tag'] = tag
                yield batch


def make_sampling_step(device):
    """train_univ_sampling.py 的单 batch 步骤：tag 是采样率字符串，如 '4'。"""

    def step(model, batch, phase):
        im = batch['im_input'].to(device)
        k = batch['k_input'].to(device)
        mask = batch['mask'].to(device)
        gnd = torch.abs(batch['img_gnd'].to(device))

        out = torch.abs(model(im, k, mask, batch['tag'])[-1]).clamp(0, 1)
        loss = torch.sum(torch.square(out - gnd))

        psnr_vals = [
            psnr(out[j].squeeze().cpu().detach().numpy(),
                 gnd[j].squeeze().cpu().detach().numpy(), data_range=1)
            for j in range(out.shape[0])
        ]
        return loss, float(np.mean(psnr_vals))

    return step


def run(anatomy='brain', accs=(4, 8, 12, 15), n_samples=400,
        n_phase=15, n_epoch=100, batch_size=4, lr=1e-4, gamma=0.8,
        seed=0, device=None):
    """构建模型/数据/优化器并跑统一训练循环，返回 (model, history)。"""
    init_seeds(seed)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tags = [str(a) for a in accs]
    model = UniversalLDA(n_block=n_phase, anatomies=tags, channel_num=16)

    loaders = [
        DataLoader(
            AnatomyDataset(f'data/{anatomy}/{anatomy}_singlecoil_train.mat',
                           acc=acc, n=n_samples),
            batch_size=batch_size, shuffle=True, collate_fn=collate_dict)
        for acc in accs
    ]
    loader = ZippedTaggedLoader(loaders, tags)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=gamma)

    save_dir = (f"trained_models/lda/universal/checkpoints_sampling"
                f"_{'_'.join(tags)}")
    cfg = TrainConfig(save_dir=save_dir, n_phase=n_phase, n_epoch=n_epoch,
                      batch_size=batch_size, lr=lr, gamma=gamma)
    return run_phase_training(model, loader, optimizer, scheduler, cfg,
                              make_sampling_step(device), device=device)


@register('univ_sampling')
def main():
    run()
