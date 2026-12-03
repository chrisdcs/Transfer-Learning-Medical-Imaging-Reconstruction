"""统一的训练循环。

两种循环，对应旧脚本里的两类:
- run_phase_training: LDA 家族，phase 递增 -> epoch -> batch，
  scheduler 每个 phase step 一次
- run_epoch_training: 基线模型（trained_models/unet/DnCNN/HUMUS/UMRI），纯 epoch 循环，
  scheduler 每个 epoch step 一次

step_fn(model, batch, phase) -> (loss, psnr 或 None)
"""
import os

import numpy as np
import torch

from utils.checkpoint import (load_training_state, save_plain_state,
                              save_training_state)


def run_phase_training(model, loader, optimizer, scheduler, cfg, step_fn,
                       device=None, resume=True, log=print):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    save_dir = cfg.save_dir
    os.makedirs(save_dir, exist_ok=True)

    start_epoch, start_phase = 1, cfg.start_phase
    ckpt_path = os.path.join(save_dir, "checkpoint.pth")
    if resume and os.path.exists(ckpt_path):
        start_epoch, start_phase, _ = load_training_state(
            ckpt_path, model, optimizer, scheduler, map_location=device
        )
        log(f"resumed from {ckpt_path} (phase={start_phase}, epoch={start_epoch})")

    all_losses, all_psnrs = [], []
    for phase in range(start_phase, cfg.n_phase + 1, cfg.phase_stride):
        model.set_PhaseNo(phase)
        for epoch in range(start_epoch, cfg.n_epoch + 1):
            losses, psnrs = [], []
            for batch in loader:
                optimizer.zero_grad()
                loss, psnr_value = step_fn(model, batch, phase)
                loss.backward()
                optimizer.step()

                losses.append(float(loss.detach()))
                all_losses.append(float(loss.detach()))
                if psnr_value is not None:
                    psnrs.append(float(psnr_value))
                    all_psnrs.append(float(psnr_value))

            msg = f"[Phase {phase:02d}] [Epoch {epoch:02d}/{cfg.n_epoch}] Loss {np.mean(losses):.4f}"
            if psnrs:
                msg += f"  PSNR {np.mean(psnrs):.4f}"
            log(msg)

            if epoch % cfg.save_every == 0:
                save_training_state(ckpt_path, model, optimizer, scheduler, phase, epoch)

        start_epoch = 1
        scheduler.step()
        save_training_state(
            os.path.join(save_dir, f"checkpoint_{phase}.pth"),
            model, optimizer, scheduler, phase, cfg.n_epoch,
        )

    return model, {"loss": all_losses, "psnr": all_psnrs}


def run_epoch_training(model, loader, optimizer, scheduler, cfg, step_fn,
                       device=None, resume=True, plain_ckpt=False,
                       plain_name_fmt="model_{epoch}.pth", log=print):
    """基线模型的纯 epoch 循环（无 phase）。

    与 run_phase_training 的差异:
    - 不调用 model.set_PhaseNo，step_fn 收到 phase=None
    - scheduler 每个 epoch step 一次（LDA 家族是每个 phase 一次）
    - plain_ckpt=True 时按旧 DnCNN/UMRI/InitCNN 的习惯存裸 state_dict，
      文件名用 plain_name_fmt 格式化（默认 model_<epoch>.pth，
      InitCNN 旧脚本用 .pt），且不支持 resume；
      否则存 dict 到 checkpoint.pth（旧 trained_models/unet/HUMUS 格式），支持 resume。
    旧脚本 resume 后 scheduler.step() x3 的 hack 未复现（只影响断点续训的 lr）。
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    save_dir = cfg.save_dir
    os.makedirs(save_dir, exist_ok=True)

    start_epoch = 1
    ckpt_path = os.path.join(save_dir, "checkpoint.pth")
    if resume and not plain_ckpt and os.path.exists(ckpt_path):
        start_epoch, _, _ = load_training_state(
            ckpt_path, model, optimizer, scheduler, map_location=device
        )
        log(f"resumed from {ckpt_path} (epoch={start_epoch})")

    all_losses, all_psnrs = [], []
    for epoch in range(start_epoch, cfg.n_epoch + 1):
        losses, psnrs = [], []
        for batch in loader:
            optimizer.zero_grad()
            loss, psnr_value = step_fn(model, batch, None)
            loss.backward()
            optimizer.step()

            losses.append(float(loss.detach()))
            all_losses.append(float(loss.detach()))
            if psnr_value is not None:
                psnrs.append(float(psnr_value))
                all_psnrs.append(float(psnr_value))

        msg = f"[Epoch {epoch:02d}/{cfg.n_epoch}] Loss {np.mean(losses):.4f}"
        if psnrs:
            msg += f"  PSNR {np.mean(psnrs):.4f}"
        log(msg)

        scheduler.step()
        if epoch % cfg.save_every == 0:
            if plain_ckpt:
                name = plain_name_fmt.format(epoch=epoch)
                save_plain_state(os.path.join(save_dir, name), model)
            else:
                save_training_state(ckpt_path, model, optimizer, scheduler,
                                    epoch=epoch)

    return model, {"loss": all_losses, "psnr": all_psnrs}
