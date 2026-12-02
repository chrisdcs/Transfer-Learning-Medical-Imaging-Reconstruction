"""统一实验入口（重构中的骨架）。

用法:
    python run.py --list
    python run.py <experiment_name>
"""
import argparse

from training.experiments import REGISTRY, available, load_all


def main():
    load_all()

    parser = argparse.ArgumentParser(description="统一实验入口（重构中）")
    parser.add_argument("experiment", nargs="?", help="实验名，见 --list")
    parser.add_argument("--list", action="store_true", help="列出已注册实验")
    args = parser.parse_args()

    if args.list or not args.experiment:
        names = available()
        print("已注册实验:" if names else "尚未注册任何实验（骨架阶段）")
        for name in names:
            print(f"  - {name}")
        return

    if args.experiment not in REGISTRY:
        raise SystemExit(f"未知实验: {args.experiment}（用 --list 查看）")

    REGISTRY[args.experiment]()


if __name__ == "__main__":
    main()
