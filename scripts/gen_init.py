"""预处理：用训练好的 InitCNN 生成 init 数据 .mat（供 InitDataset / `init` 实验使用）。

输出 data/<anatomy>/<anatomy>_singlecoil_{train,test}_init_<acc>.mat，
字段: k_space（InitCNN 预测的 k-space）, images, inits（预测的图像）, masks。
"""
import torch
import numpy as np
from torch.utils.data import DataLoader
from utils.dataset import AnatomyDataset, collate_dict

from utils.model import InitCNN

import scipy.io as scio


model = InitCNN()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.load_state_dict(torch.load('trained_models/lda/brain/initNet_10/model_100.pt'))

model.to(device)
acc = 10
anatomy_train = AnatomyDataset('data/brain/brain_singlecoil_train.mat', acc=acc, n=1000)
anatomy_test = AnatomyDataset('data/brain/brain_singlecoil_test.mat', acc=acc, n=1000)

train_loader = DataLoader(anatomy_train, batch_size=1, shuffle=False, collate_fn=collate_dict)
test_loader = DataLoader(anatomy_test, batch_size=1, shuffle=False, collate_fn=collate_dict)


def run(loader):
    k_space, images, inits, masks = [], [], [], []
    for data in loader:
        k_und = data['k_input'].to(device)
        mask = data['mask'].to(device)

        with torch.no_grad():
            output = model(k_und, mask)

        output = output.cpu().detach().numpy().squeeze()
        recon = np.abs(np.fft.ifft2(output, norm='ortho'))

        k_space.append(output)
        images.append(data['img_gnd'].numpy().squeeze())
        inits.append(recon)
        masks.append(mask.cpu().detach().numpy().squeeze())

    return {'k_space': np.array(k_space), 'images': np.array(images),
            'masks': np.array(masks), 'inits': np.array(inits)}


scio.savemat('data/brain/brain_singlecoil_train_init_10.mat', run(train_loader))
scio.savemat(f'data/brain/brain_singlecoil_test_init_{acc}.mat', run(test_loader))
