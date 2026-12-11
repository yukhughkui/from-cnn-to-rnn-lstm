"""龙族字符级 LSTM 续写器: 本地网页应用(Flask)。

启动(一条命令, 自动打开浏览器):
    cd d:\\DeepStudy\\Project2\\longzu
    D:\\DeepStudy\\Anaconda\\envs\\torch_env\\python.exe -m src.app

可选参数:
    --port 7860        端口
    --host 127.0.0.1   监听地址
    --no-browser       不自动打开浏览器
    --ckpt <path>      指定 checkpoint

接口:
    GET  /              页面
    GET  /api/info      模型信息(词表/参数量/验证与测试指标)
    POST /api/generate  {prime, temperature, length, num, top_k} -> {samples: [...]}
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import socket
import threading
import time
import webbrowser
from pathlib import Path
from typing import Dict, List

import torch
from flask import Flask, Response, jsonify, request

if __package__ in (None, ""):          # 支持 python src/app.py 直接运行
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.generate import DEFAULT_DEVICE, generate_text, load_checkpoint
else:
    from .generate import DEFAULT_DEVICE, generate_text, load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = PROJECT_ROOT / "checkpoints" / "char_lstm_best.pt"
PID_FILE = PROJECT_ROOT / "results" / "webapp.pid"
WEB_DIR = Path(__file__).resolve().parent / "web"

app = Flask(__name__)
app.json.ensure_ascii = False

_lock = threading.Lock()
_state: Dict = {}


# --------------------------------------------------------------------------- #
# 模型加载(只做一次)
# --------------------------------------------------------------------------- #
def get_state(ckpt_path: Path = DEFAULT_CKPT) -> Dict:
    if "model" in _state:
        return _state
    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到 checkpoint: {ckpt_path}")
    model, tokenizer, meta = load_checkpoint(ckpt_path, DEFAULT_DEVICE)
    cfg = meta["model_config"]
    info = {
        "checkpoint": ckpt_path.name,
        "device": str(DEFAULT_DEVICE),
        "vocab_size": cfg["vocab_size"],
        "embed_dim": cfg["embed_dim"],
        "hidden_size": cfg["hidden_size"],
        "num_layers": cfg["num_layers"],
        "params": sum(p.numel() for p in model.parameters()),
        "seq_len": meta.get("seq_len"),
        "val": meta.get("metrics", {}),
    }
    metrics_file = PROJECT_ROOT / "results" / "metrics" / "char_lstm.json"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        info["test"] = m.get("test", {})
        info["train_chars"] = m.get("data", {}).get("n_chars_clean")
        info["steps"] = m.get("steps")
        info["wall_time_sec"] = m.get("wall_time_sec")
    _state.update(model=model, tokenizer=tokenizer, info=info)
    return _state


# --------------------------------------------------------------------------- #
# 路由
# --------------------------------------------------------------------------- #
@app.get("/")
def index() -> Response:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    return Response(html, mimetype="text/html; charset=utf-8")


@app.get("/api/info")
def api_info() -> Response:
    return jsonify(get_state()["info"])


@app.post("/api/generate")
def api_generate() -> Response:
    body = request.get_json(silent=True) or {}
    prime = str(body.get("prime", "")).strip()
    if not prime:
        return jsonify({"error": "请先输入开头(prime)"}), 400
    if len(prime) > 120:
        return jsonify({"error": "开头请控制在 120 字以内"}), 400
    try:
        temperature = min(1.5, max(0.1, float(body.get("temperature", 0.8))))
        length = min(800, max(20, int(body.get("length", 300))))
        num = min(6, max(1, int(body.get("num", 3))))
        top_k = min(300, max(0, int(body.get("top_k", 50))))
    except (TypeError, ValueError):
        return jsonify({"error": "参数格式不正确"}), 400

    state = get_state()
    model, tokenizer = state["model"], state["tokenizer"]
    base_seed = int(time.time() * 1000) % 100000
    samples: List[Dict] = []
    t0 = time.time()
    with _lock:
        for i in range(num):
            seed = base_seed + i
            txt = generate_text(
                model, tokenizer, prime, length,
                temperature=temperature, top_k=top_k, top_p=1.0,
                device=DEFAULT_DEVICE, seed=seed,
            )
            samples.append({"text": txt, "seed": seed})
    return jsonify({
        "samples": samples,
        "elapsed_sec": round(time.time() - t0, 2),
        "settings": {"temperature": temperature, "length": length,
                     "num": num, "top_k": top_k},
    })


# --------------------------------------------------------------------------- #
# 启动
# --------------------------------------------------------------------------- #
def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def _choose_port(host: str, preferred: int, auto: bool) -> int:
    """优先用指定端口; auto=True 且被占用时向后顺延, 避免用户手动改参数。"""
    if _port_free(host, preferred):
        return preferred
    if not auto:
        raise SystemExit(f"端口 {preferred} 已被占用, 请用 --port 换一个端口, 或加 --auto-port")
    for port in range(preferred + 1, preferred + 31):
        if _port_free(host, port):
            print(f"  端口 {preferred} 已被占用, 自动改用 {port}", flush=True)
            return port
    raise SystemExit(f"端口 {preferred}-{preferred + 30} 都被占用, 请先关闭其他服务")


def _write_pid_file(port: int, url: str) -> None:
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(json.dumps({"pid": os.getpid(), "port": port, "url": url},
                                   ensure_ascii=False), encoding="utf-8")

    def _cleanup() -> None:
        try:
            meta = json.loads(PID_FILE.read_text(encoding="utf-8"))
            if meta.get("pid") == os.getpid():
                PID_FILE.unlink()
        except OSError:
            pass

    atexit.register(_cleanup)


def main() -> None:
    ap = argparse.ArgumentParser(description="龙族字符级 LSTM 续写器(本地网页)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--auto-port", action="store_true", help="端口被占用时自动顺延")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = ap.parse_args()

    info = get_state(Path(args.ckpt))["info"]
    port = _choose_port(args.host, args.port, args.auto_port)
    url = f"http://{args.host}:{port}"
    print("=" * 62)
    print("  龙族 · 字符级 LSTM 续写器")
    print(f"  模型: {info['checkpoint']}  vocab={info['vocab_size']}  "
          f"params={info['params']:,}  设备={info['device']}")
    print(f"  访问地址: {url}")
    print("  停止服务: 双击 停止服务.bat, 或在本窗口按 Ctrl + C")
    print("=" * 62, flush=True)

    _write_pid_file(port, url)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
