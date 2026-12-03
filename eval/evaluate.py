"""统一评估循环：加载好权重的模型在测试集上逐切片算 PSNR / SSIM。

与训练循环（training/trainer.py）的差别：无梯度、无优化器、不存 checkpoint；
测试集不 shuffle；返回逐切片指标和均值 / 标准差。

predict_fn(model, batch) -> 重建图像 tensor（B, 1, H, W），取值范围 [0, 1]。
loader 必须用 utils.dataset 的 dict 版 Dataset + collate_dict。
"""
import numpy as np
import torch

from utils.general import init_seeds
from utils.metrics import psnr_ssim


def lda_predict(device, tag=None):
    """LDA 家族的前向：输出取最后一层，abs 后 clamp 到 [0, 1]。

    tag=None 用于 IndependentLDA（及同签名的 Mamba_LDA 等）；
    UniversalLDA 需要传解剖名 / 采样率，如 tag='brain'。
    """

    def predict(model, batch):
        args = (batch['im_input'].to(device), batch['k_input'].to(device),
                batch['mask'].to(device))
        if tag is not None:
            args = args + (tag,)
        return torch.abs(model(*args)[-1]).clamp(0, 1)

    return predict


def unet_predict(device):
    """UNet：forward(im, k, mask)，输出 abs，不 clamp（与 notebook / train_UNet.py 一致）。"""

    def predict(model, batch):
        return torch.abs(model(batch['im_input'].to(device), batch['k_input'].to(device),
                               batch['mask'].to(device)))

    return predict


def humus_predict(device):
    """HUMUS-Net：forward(k, mask)，输出 abs，不 clamp。"""

    def predict(model, batch):
        return torch.abs(model(batch['k_input'].to(device), batch['mask'].to(device)))

    return predict


def umri_predict(device, tag):
    """UMRI / UDnCn：forward(im, k, mask, tag)，输出不是 list，abs 后 clamp 到 [0, 1]。"""

    def predict(model, batch):
        return torch.abs(model(batch['im_input'].to(device), batch['k_input'].to(device),
                               batch['mask'].to(device), tag)).clamp(0, 1)

    return predict


def dncn_predict(device):
    """DnCn：forward(im, k, mask)，输出 abs 后 clamp 到 [0, 1]（与 notebook 一致）。"""

    def predict(model, batch):
        return torch.abs(model(batch['im_input'].to(device), batch['k_input'].to(device),
                               batch['mask'].to(device))).clamp(0, 1)

    return predict


def evaluate(model, loader, predict_fn, device=None, seed=0, phase=None,
             max_batches=None, log=print):
    """返回 dict:
        psnr / ssim         逐切片指标列表（按 loader 顺序）
        psnr_mean / psnr_std / ssim_mean / ssim_std
    phase: 给定则先 model.set_PhaseNo(phase)；None 表示用模型当前的 phase。
    seed: 笛卡尔 mask 在 Dataset 里随机生成，固定种子保证同一 checkpoint 可复现。
    max_batches: 只评估前几个 batch（快速检查用）。
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    if phase is not None:
        model.set_PhaseNo(phase)

    init_seeds(seed)

    psnrs, ssims = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            out = predict_fn(model, batch).cpu().numpy()
            gnd = np.abs(batch['img_gnd'].numpy())
            for j in range(out.shape[0]):
                p, s = psnr_ssim(out[j].squeeze(), gnd[j].squeeze())
                psnrs.append(float(p))
                ssims.append(float(s))

    result = {
        'psnr': psnrs,
        'ssim': ssims,
        'psnr_mean': float(np.mean(psnrs)),
        'psnr_std': float(np.std(psnrs)),
        'ssim_mean': float(np.mean(ssims)),
        'ssim_std': float(np.std(ssims)),
    }
    if log:
        log(f"[eval] n={len(psnrs)}  PSNR {result['psnr_mean']:.4f} ± {result['psnr_std']:.4f}"
            f"  SSIM {result['ssim_mean']:.4f} ± {result['ssim_std']:.4f}")
    return result
