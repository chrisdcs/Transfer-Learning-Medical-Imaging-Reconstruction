"""统一 checkpoint 保存 / 加载。

旧代码里存在两种格式，这里都显式支持，避免再靠记忆区分：
- 独立模型: 裸 state_dict（save_plain_state / load_plain_state）
- 通用模型: 含 state_dict/optimizer/scheduler/phase/epoch 的字典
  （save_training_state / load_training_state）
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
