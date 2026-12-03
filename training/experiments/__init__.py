"""实验注册表。

每个实验一个文件，用 @register("名字") 注册一个无参函数，函数内部完成
模型 / 数据 / 优化器构建并调用 training.trainer。文件按类型放在两个子包里:
- train/    从头训练
- transfer/ 加载预训练权重后在新域上微调
"""
from importlib import import_module
from pkgutil import iter_modules

REGISTRY = {}


def register(name):
    def decorator(fn):
        REGISTRY[name] = fn
        return fn
    return decorator


def load_all():
    """导入 train/ 和 transfer/ 下所有实验模块，触发注册。"""
    for sub in ("train", "transfer"):
        package = import_module(f"{__name__}.{sub}")
        for module in iter_modules(package.__path__):
            if module.name.startswith("_"):
                continue
            import_module(f"{package.__name__}.{module.name}")


def available():
    return sorted(REGISTRY)
