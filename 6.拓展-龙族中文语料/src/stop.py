"""停止本地续写服务(供 停止服务.bat 双击调用)。

顺序:
    1. 读取 results/webapp.pid 记录的进程号, 确认是 python 后结束;
    2. 兜底: 扫描 7860-7879 端口上的 LISTENING 进程, 只结束 python 进程;
    3. 删除 PID 文件并打印结果。
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PID_FILE = ROOT / "results" / "webapp.pid"
PORTS = range(7860, 7880)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _process_name(pid: int) -> str:
    """返回小写进程名(取不到则空串)。"""
    out = _run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"]).stdout.strip()
    if not out or out.startswith("信息") or out.startswith("INFO"):
        return ""
    m = re.match(r'"([^"]+)"', out.splitlines()[0])
    return m.group(1).lower() if m else ""


def _kill(pid: int, why: str) -> bool:
    r = _run(["taskkill", "/F", "/PID", str(pid)])
    if r.returncode == 0:
        print(f"  已结束进程 {pid}  ({why})")
        return True
    print(f"  结束进程 {pid} 失败: {(r.stderr or r.stdout).strip()}")
    return False


def _listening_pids() -> dict[int, int]:
    """解析 netstat, 返回 {端口: PID}, 只保留 PORTS 范围内的监听。"""
    out = _run(["netstat", "-ano", "-p", "tcp"]).stdout
    found: dict[int, int] = {}
    for line in out.splitlines():
        m = re.search(r":(\d+)\s+\S+\s+LISTENING\s+(\d+)", line)
        if not m:
            continue
        port, pid = int(m.group(1)), int(m.group(2))
        if port in PORTS:
            found[port] = pid
    return found


def main() -> int:
    print("=" * 50)
    print("  正在停止 龙族续写器 ...")
    print("=" * 50)

    killed = 0
    handled: set[int] = set()

    if PID_FILE.exists():
        try:
            meta = json.loads(PID_FILE.read_text(encoding="utf-8"))
            pid = int(meta.get("pid") or 0)
        except (OSError, ValueError, json.JSONDecodeError):
            pid = 0
        if pid and "python" in _process_name(pid):
            killed += _kill(pid, "PID 文件记录")
            handled.add(pid)

    for port, pid in sorted(_listening_pids().items()):
        if pid in handled:
            continue
        if "python" not in _process_name(pid):
            print(f"  端口 {port} 被非 python 进程 {pid} 占用, 已跳过")
            continue
        killed += _kill(pid, f"端口 {port}")
        handled.add(pid)

    try:
        PID_FILE.unlink(missing_ok=True)
    except OSError:
        pass

    print("-" * 50)
    if killed:
        print(f"  已停止 {killed} 个续写服务进程, 可以关闭本窗口了。")
    else:
        print("  没有发现正在运行的续写服务(端口 7860-7879 无 python 监听)。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
