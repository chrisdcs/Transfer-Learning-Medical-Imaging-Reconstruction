"""图像质量指标。图像取值范围固定为 [0, 1]，与旧脚本 / notebook 的 data_range=1 一致。"""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

DATA_RANGE = 1.0


def psnr_ssim(image, reference):
    """单张 2D 图像的 (PSNR, SSIM)。

    image / reference: 同形状的 2D 实数数组，取值范围 [0, 1]。
    """
    return (peak_signal_noise_ratio(image, reference, data_range=DATA_RANGE),
            structural_similarity(image, reference, data_range=DATA_RANGE))
