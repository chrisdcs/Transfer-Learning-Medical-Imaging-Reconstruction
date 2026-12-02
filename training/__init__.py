"""统一训练入口（重构中）。

骨架阶段只提供基础设施：
- config:    配置数据结构
- checkpoint: 统一保存 / 加载
- trainer:   统一的 phase / epoch 训练循环

旧脚本保持原样可运行，待各实验逐个迁移到 experiments/ 下。
"""
