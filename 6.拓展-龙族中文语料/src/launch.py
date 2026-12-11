"""双击启动入口: 先给中文提示, 再加载模型并启动本地网页服务。

由 启动龙族续写.bat 调用:
    python -m src.launch
额外参数会原样传给 src.app(例如 --port 8000 / --no-browser)。
"""

from __future__ import annotations

import sys


def _set_title() -> None:
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleTitleW("龙族续写器 - 运行中")
    except Exception:
        pass


def main() -> None:
    _set_title()
    print("=" * 62, flush=True)
    print("  龙族 · 字符级 LSTM 续写器", flush=True)
    print("  正在加载模型并启动本地网页服务，请稍候（首次启动可能要几十秒）...", flush=True)
    print("  浏览器会自动打开；若没有自动打开，请手动复制窗口里的访问地址。", flush=True)
    print("  想停止服务时：双击 停止服务.bat，或在本窗口按 Ctrl + C。", flush=True)
    print("=" * 62, flush=True)
    print(flush=True)

    from .app import main as app_main

    sys.argv = [sys.argv[0], "--auto-port", *sys.argv[1:]]
    app_main()


if __name__ == "__main__":
    main()
