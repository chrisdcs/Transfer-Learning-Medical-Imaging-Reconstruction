"""评估表格脚本的公共部分（universal.py / cross_dataset.py 等共用）。

每个 notebook 迁成一个文件：只写 ENTRIES 表和 build_model，
逐条跑、打印、写 results/<name>.csv + _per_slice.json 的流程在这里。

与 notebook 的差异:
- 测试 loader 不 shuffle，mask 种子固定（notebook 每次跑数字都略有不同）
- 每条独立统计，结果不累加到前一条的列表
- checkpoint 缺失的条目标记 status=missing 后继续，不中断
"""
import argparse
import csv
import dataclasses
import json
import os

import torch
from torch.utils.data import DataLoader

from eval.evaluate import evaluate
from utils.checkpoint import load_ckpt
from utils.dataset import AnatomyDataset, collate_dict


@dataclasses.dataclass
class Entry:
    name: str
    cells: str               # 对应 notebook 的 code cell 编号
    ckpt: str
    test: str                # 测试集解剖名（data/<test>/<test>_singlecoil_test.mat）
    acc: float
    n: int
    mask: str
    kind: str = 'ind'        # 模型类型，由各脚本的 build_model 解释
    anatomies: tuple = ()    # UniversalLDA / Meta / UDnCn 的构造参数
    add_anatomy: str = None  # UniversalLDA 构造后再 add_anatomy 的目标域
    tag: str = None          # 前向用的 tag（UniversalLDA / Meta / UDnCn）
    phase: int = None        # None 表示用模型默认 phase（= n_block）
    bn_train: bool = False   # True: BatchNorm 用 batch 统计量（notebook 那段没调 model.eval()）


FIELDS = ['name', 'cells', 'kind', 'ckpt', 'test', 'acc', 'mask', 'n', 'n_eval', 'phase',
          'status', 'psnr_mean', 'psnr_std', 'ssim_mean', 'ssim_std']


def run_entry(entry, device, build_model, limit=None):
    """评估一条，返回 (表格行, 逐切片指标 或 None)。

    build_model(entry, device) -> (model, predict_fn)；checkpoint 缺失时行里标 status=missing。
    """
    row = {'name': entry.name, 'cells': entry.cells, 'kind': entry.kind, 'ckpt': entry.ckpt,
           'test': entry.test, 'acc': entry.acc, 'mask': entry.mask, 'n': entry.n,
           'phase': entry.phase}
    if not os.path.exists(entry.ckpt):
        row['status'] = 'missing'
        return row, None

    model, predict = build_model(entry, device)
    dataset = AnatomyDataset(f'data/{entry.test}/{entry.test}_singlecoil_test.mat',
                             acc=entry.acc, n=entry.n, mask_type=entry.mask)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_dict)
    res = evaluate(model, loader, predict, device=device, phase=entry.phase,
                   max_batches=limit, log=None, bn_train=entry.bn_train)
    del model

    row.update(status='ok', n_eval=len(res['psnr']), **{k: res[k] for k in
                                                        ('psnr_mean', 'psnr_std', 'ssim_mean', 'ssim_std')})
    return row, {'psnr': res['psnr'], 'ssim': res['ssim']}


def load_previous(out_dir, name):
    """读取上一次的结果，行按条目名索引；文件不存在则返回空。"""
    csv_path = os.path.join(out_dir, f'{name}.csv')
    json_path = os.path.join(out_dir, f'{name}_per_slice.json')
    rows, per_slice = {}, {}
    if os.path.exists(csv_path):
        with open(csv_path, encoding='utf-8') as f:
            rows = {r['name']: r for r in csv.DictReader(f)}
    if os.path.exists(json_path):
        with open(json_path, encoding='utf-8') as f:
            per_slice = json.load(f)
    return rows, per_slice


def run_table(entries, build_model, name, argv=None):
    """解析参数并跑完整张表。name 是 notebook 的名字，用作输出文件名。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', default='', help='只跑名字包含该子串的条目')
    parser.add_argument('--limit', type=int, default=None, help='每条只评估前 N 个切片')
    parser.add_argument('--out-dir', default='results')
    args = parser.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    selected = [e for e in entries if args.only in e.name]

    # 与已有结果合并：只更新本次跑的条目，其余条目保留上次的数字
    rows, per_slice = load_previous(args.out_dir, name)
    for i, entry in enumerate(selected, 1):
        print(f'[{i}/{len(selected)}] {entry.name}  (cell {entry.cells})')
        row, slices = run_entry(entry, device, build_model, args.limit)
        if slices is None:
            print('    checkpoint 缺失，跳过')
            per_slice.pop(entry.name, None)
        else:
            per_slice[entry.name] = slices
            print(f"    PSNR {row['psnr_mean']:.4f} ± {row['psnr_std']:.4f}"
                  f"  SSIM {row['ssim_mean']:.4f} ± {row['ssim_std']:.4f}")
        rows[entry.name] = row

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, f'{name}.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[e.name] for e in entries if e.name in rows)
    json_path = os.path.join(args.out_dir, f'{name}_per_slice.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(per_slice, f)
    print(f'\n已写入 {csv_path} 和 {json_path}')
