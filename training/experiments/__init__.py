"""实验注册表。

每个实验一个文件，用 @register("名字") 注册一个无参函数，函数内部完成
模型 / 数据 / 优化器构建并调用 training.trainer。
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
    """导入本包下所有实验模块，触发注册。"""
    for module in iter_modules(__path__):
        if module.name.startswith("_") or module.name == "base":
            continue
        import_module(f"{__name__}.{module.name}")


def available():
    return sorted(REGISTRY)
