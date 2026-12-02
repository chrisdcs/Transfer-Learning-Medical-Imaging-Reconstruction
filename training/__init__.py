"""训练相关代码（训练循环 / 配置 / 实验注册）。

- trainer:     统一的 phase / epoch 训练循环
- config:      训练配置数据结构
- experiments: 每个实验一个文件，用 @register("名字") 注册

Dataset 和 checkpoint 的存取是训练与评估共用的，放在 utils.dataset / utils.checkpoint。
评估代码在与 training 平级的 eval 包里。
"""
