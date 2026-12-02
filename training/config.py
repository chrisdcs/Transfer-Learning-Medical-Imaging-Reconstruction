"""实验配置的数据结构。

只描述"训练需要哪些参数"，不包含任何构建逻辑；
具体构建交给各实验文件，避免把数据集 / 模型耦合进配置。
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    """数据集配置，对应 utils.dataset 里的几种 Dataset。"""

    kind: str                       # anatomy | universal | universal_sampling | init | anatomy_split
    files: List[str] = field(default_factory=list)
    acc: float = 5
    mask: str = "cartesian"
    n: int = 400
    sampling_rates: Optional[List[float]] = None


@dataclass
class TrainConfig:
    """训练与 checkpoint 配置，字段与旧脚本保持一致。"""

    save_dir: str
    n_phase: int = 15
    n_epoch: int = 50
    batch_size: int = 1
    lr: float = 1e-4
    gamma: float = 0.5
    lr_step_size: int = 1
    start_phase: int = 3
    phase_stride: int = 2
    save_every: int = 10
    seed: int = 0
