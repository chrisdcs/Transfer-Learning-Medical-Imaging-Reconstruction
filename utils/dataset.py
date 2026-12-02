import torch.nn as nn
import scipy.io as scio
from torch.utils.data import Dataset, default_collate
import numpy as np
import utils.compressed_sensing as cs

# ===========================================================================
# 旧版 Dataset（tuple 返回）。仅供尚未删除的旧脚本使用，旧脚本删除后本区整段删除。
# ===========================================================================
class anatomy_split_data(Dataset):
    def __init__(self, file, acc, n, mask=None):
        # acc: acceleration rate
        self.data = scio.loadmat(file)
        self.acc = acc
        self.n = n
        self.mask = mask
    
    def __len__(self):
        return min(self.n,len(self.data['images']))
    
    def __getitem__(self, idx):
        # 返回 11-tuple：配对学习用，把一个 mask 分成两半各做一次 undersample
        # 顺序: (im_und, k_und, mask, img_gnd, k_gnd,  im_und1, k_und1, mask1,  im_und2, k_und2, mask2)
        # 语义: im_und=欠采样图像输入, k_und=欠采样k输入, mask=全mask, img_gnd=真值图像, k_gnd=真值k-space
        #       后半段是 mask 两半分别的欠采样结果（配对学习的两个视图）
        image = self.data['images'][idx][None,:,:]
        k_space = self.data['k_space'][idx][None,:,:]
        
        if not self.mask or self.mask == 'cartesian':
            mask, indices = cs.cartesian_mask(image.shape, acc=self.acc, centred=True, return_idx=True)
        n = len(indices)
        mask1 = mask.copy()
        mask1[0, indices[:n//2], :] = 0
        mask2 = mask.copy()
        mask2[0, indices[n//2:], :] = 0
        im_und, k_und = cs.undersample(image, mask, centred=True)
        
        im_und1, k_und1 = cs.undersample(image, mask1, centred=True)
        im_und2, k_und2 = cs.undersample(image, mask2, centred=True)
        
        return im_und.astype(np.complex64), k_und.astype(np.complex64), mask.astype(np.float32), image.astype(np.complex64), k_space.astype(np.complex64), \
                im_und1.astype(np.complex64), k_und1.astype(np.complex64), mask1.astype(np.float32), \
                im_und2.astype(np.complex64), k_und2.astype(np.complex64), mask2.astype(np.float32)

class anatomy_data(Dataset):
    def __init__(self, file, acc, n, mask=None):
        # acc: acceleration rate
        self.data = scio.loadmat(file)
        self.acc = acc
        self.n = n
        self.mask = mask

    def __len__(self):
        return min(self.n,len(self.data['images']))

    def __getitem__(self, idx):
        # 返回 5-tuple（常规独立训练用）
        # 顺序: (im_und, k_und, mask, img_gnd, k_gnd)
        # 语义: im_und=欠采样图像输入, k_und=欠采样k-space输入, mask=undersampling mask,
        #       img_gnd=真值图像(loss target), k_gnd=真值k-space
        # 注意: cartesian_mask 每次调用生成不同随机位置 → 天然 data augmentation
        image = self.data['images'][idx][None,:,:]
        k_space = self.data['k_space'][idx][None,:,:]
        
        if not self.mask or self.mask == 'cartesian':
            mask = cs.cartesian_mask(image.shape, acc=self.acc, centred=True)
        elif self.mask == 'radial':
            mask = cs.radial_mask(image.shape, acc=self.acc, centred=True)
        im_und, k_und = cs.undersample(image, mask, centred=True)
        
        return im_und.astype(np.complex64), k_und.astype(np.complex64), mask.astype(np.float32), image.astype(np.complex64), k_space.astype(np.complex64)
    
class init_data(Dataset):
    def __init__(self, file, n):
        # acc: acceleration rate
        self.data = scio.loadmat(file)
        self.n = n
    
    def __len__(self):
        return min(self.n,len(self.data['images']))
    
    def __getitem__(self, idx):
        # 返回 4-tuple（InitCNN 预生成 init 数据训练用，没有欠采样步骤）
        # 顺序: (im_input, img_gnd, k_input, mask)
        # 语义: im_input=InitCNN预测的图像域(float32！loss前需complex), img_gnd=真值图像(loss target),
        #       k_input=InitCNN预测的k-space(complex), mask=undersampling mask(固定,不是每次随机)
        # ⚠️ 和 anatomy_data 顺序不同！旧脚本里解包为 im_und, img_gnd, k_und, mask → 变量名实际对不上
        # ⚠️ .mat 文件没有真值 k-space（gen_init.py 只存了 InitCNN 预测输出, 没存原始 k_space）
        image = self.data['images'][idx][None,:,:]
        k_space = self.data['k_space'][idx][None,:,:]
        mask = self.data['masks'][idx][None,:,:]
        init = self.data['inits'][idx][None,:,:]
        
        #init_img = np.fft.ifft2(k_space, norm='ortho')
        #init_img = np.abs(init_img)
        #init_img = (init_img - np.min(init_img)) / (np.max(init_img) - np.min(init_img))
        
        return init.astype(np.float32), image.astype(np.complex64), k_space.astype(np.complex64), mask.astype(np.float32)
    
    
class universal_data(Dataset):
    def __init__(self, files, acc, mask=None, n=400):
        # acc: acceleration rate
        self.universal_image = []
        self.universal_k_space = []
        
        self.anatomy_names = []
        self.n_anatomy = len(files)
        
        self.mask = mask
        
        anatomies = []
        for file in files:
            anatomies.append(scio.loadmat(file))
            self.anatomy_names.append(file.split('/')[1])
        
        for j in range(self.n_anatomy):
            for i in range(min(n,len(anatomies[j]['images']))):
                self.universal_image.append(anatomies[j]['images'][i])
                self.universal_k_space.append(anatomies[j]['k_space'][i])
        
        self.acc = acc

    def __len__(self):
        return len(self.universal_image)

    def __getitem__(self, idx):
        # 返回 6-tuple（UniversalLDA 跨解剖训练用）
        # 顺序: (im_und, k_und, mask, img_gnd, k_gnd, anatomy)
        # 语义: 前 5 个同 anatomy_data, 第 6 个是解剖名字(str, 如 'brain')传给 UniversalLDA.forward()
        image = self.universal_image[idx][None,:,:]
        k_space = self.universal_k_space[idx][None,:,:]
        
        if self.mask == 'radial':
            mask = cs.radial_mask(image.shape, acc=self.acc, centred=True)
        else:
            mask = cs.cartesian_mask(image.shape, acc=self.acc, centred=True)
        im_und, k_und = cs.undersample(image, mask, centred=True)
        
        return im_und.astype(np.complex64), k_und.astype(np.complex64), mask.astype(np.float32), image.astype(np.complex64), k_space.astype(np.complex64), self.anatomy_names[idx % self.n_anatomy]
    
    
class universal_sampling_data(Dataset):
    def __init__(self, file, sampling_rates, mask):
        self.universal_image = []
        self.universal_k_space = []
        
        self.sampling_rates = []
        self.n_sampling = len(sampling_rates)
        
        self.mask = mask
        
        sampling_data = []
        sampling_data.append(scio.loadmat(file))
        n = len(sampling_data[0]['images'])
        n = min(300, n)
        self.n = n
        for rate in sampling_rates:
            self.sampling_rates.append(rate)
        
        #for j in range(self.n_sampling):
        for i in range(self.n):
            image = sampling_data[0]['images'][i]
            k_space = sampling_data[0]['k_space'][i]
            
            self.universal_image.append(image)
            self.universal_k_space.append(k_space)
                
        
    def __len__(self):
        return len(self.universal_image) * self.n_sampling
    
    
    def __getitem__(self, idx):
        # 返回 6-tuple（UniversalLDA 跨采样率训练用）
        # 顺序: (im_und, k_und, mask, img_gnd, k_gnd, sampling_rate)
        # 语义: 前 5 个同 anatomy_data, 第 6 个是采样率(float/int, 如 8)传给 UniversalLDA.forward()
        # 注意: __len__ 返回 n_samples * n_sampling_rates, 同一图像会被多个采样率重复 undersample
        sampling_index = idx // self.n
        idx = idx % self.n
        
        image = self.universal_image[idx][None,:,:]
        k_space = self.universal_k_space[idx][None,:,:]
        
        if self.mask == 'radial':
            mask = cs.radial_mask(image.shape, acc=self.sampling_rates[sampling_index], centred=True)
        else:
            mask = cs.cartesian_mask(image.shape, acc=self.sampling_rates[sampling_index], centred=True)
        im_und, k_und = cs.undersample(image, mask, centred=True)
        
        return im_und.astype(np.complex64), k_und.astype(np.complex64), mask.astype(np.float32), image.astype(np.complex64), k_space.astype(np.complex64), self.sampling_rates[sampling_index]


# ===========================================================================
# 新版 Dataset（dict 返回）。训练（training/）和评估（eval/）共用。
#
# 所有 __getitem__ 返回 dict，字段用实际含义命名（旧版的 tuple 顺序有错位，尤其 init_data）:
#     {
#         'im_input': 模型图像域输入（complex64，InitDataset 为 float32 实数）,
#         'k_input':  模型 k-space 输入（complex64）,
#         'mask':     undersampling mask（float32）,
#         'img_gnd':  真值图像（loss target, complex64）,
#         'k_gnd':    真值 k-space（complex64, InitDataset 没有则 None）,
#         'tag':      UniversalLDA 需要的 anatomy 名字 / 采样率（str/number, 独立模型为 None）,
#     }
# ===========================================================================
def collate_dict(batch):
    """DataLoader collate_fn：默认 collate + 处理 None/str。

    None 字段（如 InitDataset 的 k_gnd）整列保持 None；
    tag 字段可能是 str / number，收集成 Python list（不 stack）。
    """
    if not batch:
        return {}
    out = {}
    for key in batch[0]:
        vals = [item[key] for item in batch]
        # 全 None → 保持 None
        if all(v is None for v in vals):
            out[key] = None
        # str / number → 保持 list（tag 字段给 UniversalLDA 用，不 stack）
        elif all(isinstance(v, (str, int, float, np.integer, np.floating)) for v in vals):
            out[key] = vals
        # tensor / ndarray → 正常 collate
        else:
            out[key] = default_collate(vals)
    return out


# ---------------------------------------------------------------------------
# 1) AnatomyDataset: 单个解剖、常规 undersample（IndependentLDA 用）
#    行为同旧 anatomy_data
# ---------------------------------------------------------------------------
class AnatomyDataset(Dataset):
    def __init__(self, file, acc, n, mask_type='cartesian'):
        self.data = scio.loadmat(file)
        self.acc = acc
        self.n = n
        self.mask_type = mask_type

    def __len__(self):
        return min(self.n, len(self.data['images']))

    def __getitem__(self, idx):
        image = self.data['images'][idx][None, :, :]
        k_space = self.data['k_space'][idx][None, :, :]

        if self.mask_type == 'radial':
            mask = cs.radial_mask(image.shape, acc=self.acc, centred=True)
        else:
            mask = cs.cartesian_mask(image.shape, acc=self.acc, centred=True)
        im_und, k_und = cs.undersample(image, mask, centred=True)

        return {
            'im_input': im_und.astype(np.complex64),
            'k_input': k_und.astype(np.complex64),
            'mask': mask.astype(np.float32),
            'img_gnd': image.astype(np.complex64),
            'k_gnd': k_space.astype(np.complex64),
            'tag': None,
        }


# ---------------------------------------------------------------------------
# 2) UniversalDataset: 跨解剖、多 file 混合（UniversalLDA 用）
#    行为同旧 universal_data，但 tag 按文件分块正确标注（旧版有 tag 错位 bug）
# ---------------------------------------------------------------------------
class UniversalDataset(Dataset):
    def __init__(self, files, acc, n=400, mask_type='cartesian'):
        self.acc = acc
        self.mask_type = mask_type
        self.images = []
        self.k_spaces = []
        self.tags = []

        for file in files:
            mat = scio.loadmat(file)
            # anatomy 名字取路径第二段（和旧逻辑一致）
            anatomy_tag = file.split('/')[1] if '/' in file else file.split('\\')[-2] if '\\' in file else file
            for i in range(min(n, len(mat['images']))):
                self.images.append(mat['images'][i])
                self.k_spaces.append(mat['k_space'][i])
                self.tags.append(anatomy_tag)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx][None, :, :]
        k_space = self.k_spaces[idx][None, :, :]

        if self.mask_type == 'radial':
            mask = cs.radial_mask(image.shape, acc=self.acc, centred=True)
        else:
            mask = cs.cartesian_mask(image.shape, acc=self.acc, centred=True)
        im_und, k_und = cs.undersample(image, mask, centred=True)

        return {
            'im_input': im_und.astype(np.complex64),
            'k_input': k_und.astype(np.complex64),
            'mask': mask.astype(np.float32),
            'img_gnd': image.astype(np.complex64),
            'k_gnd': k_space.astype(np.complex64),
            'tag': self.tags[idx],
        }


# ---------------------------------------------------------------------------
# 3) UniversalSamplingDataset: 单解剖、多采样率 undersample（UniversalLDA 跨采样率用）
#    行为同旧 universal_sampling_data
# ---------------------------------------------------------------------------
class UniversalSamplingDataset(Dataset):
    def __init__(self, file, sampling_rates, mask_type='cartesian'):
        mat = scio.loadmat(file)
        self.n = min(300, len(mat['images']))
        self.sampling_rates = sampling_rates
        self.n_sampling = len(sampling_rates)
        self.mask_type = mask_type

        self.images = [mat['images'][i] for i in range(self.n)]
        self.k_spaces = [mat['k_space'][i] for i in range(self.n)]

    def __len__(self):
        return len(self.images) * self.n_sampling

    def __getitem__(self, idx):
        sampling_index = idx // self.n
        idx = idx % self.n
        rate = self.sampling_rates[sampling_index]

        image = self.images[idx][None, :, :]
        k_space = self.k_spaces[idx][None, :, :]

        if self.mask_type == 'radial':
            mask = cs.radial_mask(image.shape, acc=rate, centred=True)
        else:
            mask = cs.cartesian_mask(image.shape, acc=rate, centred=True)
        im_und, k_und = cs.undersample(image, mask, centred=True)

        return {
            'im_input': im_und.astype(np.complex64),
            'k_input': k_und.astype(np.complex64),
            'mask': mask.astype(np.float32),
            'img_gnd': image.astype(np.complex64),
            'k_gnd': k_space.astype(np.complex64),
            'tag': rate,
        }


# ---------------------------------------------------------------------------
# 4) SplitDataset: 配对增广（一个 mask 分成两半各做一次 undersample，迁移用）
#    行为同旧 anatomy_split_data。除标准字段外多三个配对视图字段:
#    im_v1/k_v1/mask_v1, im_v2/k_v2/mask_v2
# ---------------------------------------------------------------------------
class SplitDataset(Dataset):
    def __init__(self, file, acc, n, mask_type='cartesian'):
        self.data = scio.loadmat(file)
        self.acc = acc
        self.n = n
        self.mask_type = mask_type

    def __len__(self):
        return min(self.n, len(self.data['images']))

    def __getitem__(self, idx):
        image = self.data['images'][idx][None, :, :]
        k_space = self.data['k_space'][idx][None, :, :]

        mask, indices = cs.cartesian_mask(image.shape, acc=self.acc,
                                          centred=True, return_idx=True)
        n_idx = len(indices)
        mask1 = mask.copy()
        mask1[0, indices[:n_idx // 2], :] = 0
        mask2 = mask.copy()
        mask2[0, indices[n_idx // 2:], :] = 0

        im_und, k_und = cs.undersample(image, mask, centred=True)
        im_v1, k_v1 = cs.undersample(image, mask1, centred=True)
        im_v2, k_v2 = cs.undersample(image, mask2, centred=True)

        return {
            'im_input': im_und.astype(np.complex64),
            'k_input': k_und.astype(np.complex64),
            'mask': mask.astype(np.float32),
            'img_gnd': image.astype(np.complex64),
            'k_gnd': k_space.astype(np.complex64),
            'im_v1': im_v1.astype(np.complex64),
            'k_v1': k_v1.astype(np.complex64),
            'mask_v1': mask1.astype(np.float32),
            'im_v2': im_v2.astype(np.complex64),
            'k_v2': k_v2.astype(np.complex64),
            'mask_v2': mask2.astype(np.float32),
            'tag': None,
        }


# ---------------------------------------------------------------------------
# 5) InitDataset: InitCNN 预生成 init 数据（没有 undersample 步骤）
#    行为同旧 init_data，但返回 dict 且字段名正确。
#    没有真值 k-space（gen_init.py 只存了 InitCNN 预测输出），所以 k_gnd=None。
#    im_input 是 InitCNN 预测的 float32 实数图像，和旧脚本一样直接喂模型
#    （torch.fft.fft2 接受实数输入），不做 complex 转换。
# ---------------------------------------------------------------------------
class InitDataset(Dataset):
    def __init__(self, file, n):
        self.data = scio.loadmat(file)
        self.n = n

    def __len__(self):
        return min(self.n, len(self.data['images']))

    def __getitem__(self, idx):
        image = self.data['images'][idx][None, :, :]
        k_pred = self.data['k_space'][idx][None, :, :]
        mask = self.data['masks'][idx][None, :, :]
        init = self.data['inits'][idx][None, :, :]

        return {
            'im_input': init.astype(np.float32),  # float32！训练时需 complex()
            'k_input': k_pred.astype(np.complex64),
            'mask': mask.astype(np.float32),
            'img_gnd': image.astype(np.complex64),
            'k_gnd': None,  # init .mat 没有真值 k-space
            'tag': None,
        }
