"""评估相关代码，与 training 平级。

- evaluate:   统一评估循环 evaluate() + 各模型家族的 predict_fn
- experiments: 每个评估脚本一个文件，读 checkpoint，结果写到 results/

Dataset / checkpoint / 指标用 utils 里训练与评估共用的实现。
"""
