"""统一 checkpoint 保存 / 加载。训练（training/）和评估（eval/）共用。

旧代码里存在两种格式，这里都显式支持，避免再靠记忆区分：
- 独立模型: 裸 state_dict（save_plain_state / load_plain_state）
- 通用模型: 含 state_dict/optimizer/scheduler/phase/epoch 的字典
  （save_training_state / load_training_state）
评估 / 迁移微调时不确定格式，用 load_ckpt 自动识别。
"""
import torch


def save_training_state(path, model, optimizer=None, scheduler=None,
                        phase=None, epoch=None, extra=None):
    state = {"state_dict": model.state_dict()}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if phase is not None:
        state["phase"] = phase
    if epoch is not None:
        state["epoch"] = epoch
    if extra:
        state.update(extra)
    torch.save(state, path)
    return path


def load_training_state(path, model, optimizer=None, scheduler=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["state_dict"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt.get("epoch", 1), ckpt.get("phase", 1), ckpt


def save_plain_state(path, model):
    torch.save(model.state_dict(), path)
    return path


def load_plain_state(path, model, map_location="cpu"):
    model.load_state_dict(torch.load(path, map_location=map_location))
    return model


def load_ckpt(model, path, map_location="cpu", strict=False):
    """加载模型权重，自动识别格式：dict 格式取 ['state_dict']，裸 state_dict 直接用。

    默认 strict=False：迁移微调时模型常比 checkpoint 多出新增解剖的层（add_anatomy）。
    """
    ckpt = torch.load(path, map_location=map_location)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    model.load_state_dict(state, strict=strict)
    return model
