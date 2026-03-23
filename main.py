"""VBD 体积肌肉仿真 - 主入口

用法:
    uv run python main.py                  # 运行全部（跳过慢速VBD）
    uv run python main.py --all            # 运行全部（含VBD准静态）
    uv run python main.py test             # 仅运行Phase 1验证测试
    uv run python main.py curves           # 仅绘制DGF解析曲线
    uv run python main.py activation       # 仅运行激活动力学
    uv run python main.py demo             # 运行VBD动态演示（重力下落）
"""

import sys
import numpy as np



def run_tests():
    """Phase 1 验证测试"""
    from tests.test_phase1 import main as test_main
    return test_main()


def run_curves():
    """绘制DGF解析曲线"""
    from scripts.plot_curves import plot_analytical_curves
    plot_analytical_curves()
    import matplotlib.pyplot as plt
    plt.show()


def run_activation():
    """激活动力学验证"""
    from scripts.plot_curves import run_activation_dynamics_validation
    run_activation_dynamics_validation()
    import matplotlib.pyplot as plt
    plt.show()


def run_demo():
    """VBD动态演示：肌肉块在重力下自由下落并激活收缩"""
    from vbd_muscle.demo import run_demo as _run
    _run()

def main():
    commands = {
        'test': ('Phase 1 验证测试', run_tests),
        'curves': ('DGF 解析曲线', run_curves),
        'activation': ('激活动力学', run_activation),
        'demo': ('VBD 动态演示', run_demo),
    }
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == '--all':
            run_tests()
            from scripts.plot_curves import main as level0_main
            level0_main()
        elif cmd in commands:
            name, func = commands[cmd]
            print(f"--- {name} ---")
            func()
        else:
            print(f"未知命令: {cmd}")
            print(__doc__)
            sys.exit(1)
    else:
        # 默认：运行 demo
        print("=" * 50)
        print("VBD 体积肌肉仿真")
        print("=" * 50)
        print()
        print("可用命令:")
        for cmd, (name, _) in commands.items():
            print(f"  uv run python main.py {cmd:12s} # {name}")
        print(f"  uv run python main.py {'--all':12s} # 全部运行")
        print()

        # 运行 demo
        print("--- 运行动态演示 ---\n")
        run_demo()


if __name__ == "__main__":
    main()
