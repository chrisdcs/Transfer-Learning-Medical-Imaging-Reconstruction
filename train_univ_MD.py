# ---------------------------------------------------------------------------
# LEGACY SCRIPT: 通用模型 + 互蒸馏损失（以独立模型特征为目标）。brain+knee, acc=5。
# 状态: 重构过渡期保留原样可运行；不要在这里新增逻辑。
# 替代: 重构完成后由 training/ 下的统一配置入口接管。
# ---------------------------------------------------------------------------

import scipy.io as scio
import numpy as np
import matplotlib.pyplot as plt

import utils.compressed_sensing as cs
import torch.nn as nn
import torch

import os
import torch.nn.functional as F

from utils.dataset import universal_data
from utils.general import init_seeds
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from utils.model import UniversalLDA, IndependentLDA

n_phase = 15
n_epoch = 50

mask = 'cartesian'
acc = 5

init_seeds()
anatomies = ['brain', 'knee']#, 'cardiac']
#query = 'cardiac'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
brain_model = IndependentLDA(n_block=n_phase, channel_num=16)
knee_model = IndependentLDA(n_block=n_phase, channel_num=16)

brain_model.load_state_dict(torch.load(
    f'universal_LDA/brain/checkpoints_{acc}_sampling_{mask}/checkpoint.pth'))
knee_model.load_state_dict(torch.load(
    f'universal_LDA/knee/checkpoints_{acc}_sampling_{mask}/checkpoint.pth'))
brain_model.to(device)
knee_model.to(device)
model = UniversalLDA(n_block=n_phase, anatomies=anatomies, channel_num=16)


batch_size = 1
model.to(device)

#brain_model


dataset = universal_data(['data/brain/brain_singlecoil_train.mat', 'data/knee/knee_singlecoil_train.mat'], 
                         # 'data/cardiac/cardiac_singlecoil_train.mat'], 
                         acc=acc, mask=mask)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
#brain_dataset = anatomy_data('data/brain/brain_singlecoil_train.mat', acc=5)
#brain_loader = DataLoader(brain_dataset, batch_size=batch_size, shuffle=True)

optim = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=0.5)
save_dir = f"universal_LDA/universal_MD/checkpoints_{acc}_sampling_{mask}"

start_epoch = 1
start_phase = 3

if os.path.exists(os.path.join(save_dir, 'checkpoint.pth')):
    checkpoint = torch.load(os.path.join(save_dir, 'checkpoint.pth'))
    model.load_state_dict(checkpoint['state_dict'])
    optim.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    start_epoch = checkpoint['epoch']
    start_phase = checkpoint['phase']
    
    scheduler.step()
    scheduler.step()
    scheduler.step()
    print('Model loaded from checkpoint')

if not os.path.exists(save_dir):
    os.makedirs(save_dir)

for PhaseNo in range(start_phase, n_phase+1, 2):
    model.set_PhaseNo(PhaseNo)
    PSNR_list = []
    loss_list = []
    
    for epoch_i in range(start_epoch, n_epoch+1):
        for i, data in enumerate(loader):
            # undersampled image, k-space, mask, original image, original k-space
            im_und, k_und, mask, img_gnd, k_gnd, anatomy = data
            # print(im_und.shape, k_und.shape, mask.shape, img_gnd.shape, k_gnd.shape)
            
            im_und = im_und.to(device)
            k_und = k_und.to(device)
            mask = mask.to(device)
            img_gnd = img_gnd.to(device)
            k_gnd = k_gnd.to(device)
            
            # forward pass
            optim.zero_grad()
            output = model(im_und, k_und, mask, anatomy[0])
            output = torch.abs(output[-1]).clamp(0, 1)
            img_gnd = torch.abs(img_gnd)
            
            if anatomy[0] == 'brain':
                feature = brain_model.ImgNet(torch.complex(img_gnd, torch.zeros_like(img_gnd)))[-1]
            elif anatomy[0] == 'knee':
                feature = knee_model.ImgNet(torch.complex(img_gnd, torch.zeros_like(img_gnd)))[-1]
            
            hg = model.h_dict[anatomy[0]](
                model.ImgNet(torch.complex(img_gnd, torch.zeros_like(img_gnd)))[-1])
            
            MD_loss = torch.sum(torch.square(torch.abs(hg - feature)))
            
            loss = torch.sum(torch.square(output - img_gnd)) + 1e-3 * MD_loss
            #F.mse_loss(x_output.real, img_gnd.real) + F.mse_loss(x_output.imag, img_gnd.imag)
            loss.backward()
            optim.step()
            
            loss_list.append(loss.item())
        
            for j in range(batch_size):
                PSNR_list.append(psnr(np.abs(output[j].squeeze().cpu().detach().numpy()), img_gnd[j].squeeze().cpu().detach().numpy(), data_range=1))
            if (i+1) % 100 == 0:
                print(i+1, loss.item())
        avg_l = np.mean(loss_list)
        avg_p = np.mean(PSNR_list)
        epoch_data = '[Phase %02d] [Epoch %02d/%02d] Avg Loss: %.4f \t Avg PSNR: %.4f\n\n' % \
            (PhaseNo, epoch_i, n_epoch, avg_l, avg_p)
        print(epoch_data)
        
        if epoch_i % 10 == 0:
            checkpoint = {
                                'phase': PhaseNo,
                                'epoch': epoch_i, 
                                'state_dict': model.state_dict(),
                                'optimizer': optim.state_dict(),
                                'scheduler': scheduler.state_dict()
                             }
            torch.save(checkpoint, os.path.join(save_dir, f'checkpoint.pth'))
    start_epoch = 1
    scheduler.step()
    torch.save(checkpoint, os.path.join(save_dir, f'checkpoint_{PhaseNo}.pth'))