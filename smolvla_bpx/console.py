"""Loopback-only control panel for the standalone BPX SmolVLA commands."""

import argparse
from datetime import datetime
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import threading
from urllib.parse import urlsplit

from smolvla_bpx.dataset import HORIZON, RELEASE, REPO_ID, heldout_episodes, inspect_release
from smolvla_bpx.monitoring import BEST_DIR, PLOTS, checkpoint_dirs, latest_checkpoint
from smolvla_bpx.qdfm import METHODS
from smolvla_bpx.policy import CHECKPOINT_META, MODEL_ROOT, SUBDIR, pretrained_assets
from smolvla_bpx.trajectory import ARTIFACTS

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
POLICY_PORT = 23789
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
STEP = re.compile(r"[0-9]{6,}\Z")
TRAJECTORY = re.compile(r"trajectory_[0-9]{6,}_ep[0-9]+_[0-9a-f]{8}\Z")
TRAJECTORY_TYPES = dict(zip(ARTIFACTS, ("image/png", "text/csv", "application/json"), strict=True))


def validate_integer(data, field, low, high, default):
    value = data.get(field, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} 必须为 {low}–{high} 的整数")
    return value


def public_checkpoint(root, relative):
    if not isinstance(relative, str):
        raise ValueError("请选择一个已保存的 SmolVLA checkpoint")
    name, slash, step = relative.partition("/")
    folder = root / name
    if folder.is_symlink():
        raise ValueError("不允许使用符号链接实验目录")
    if step.startswith(BEST_DIR + "/"):
        folder = folder / BEST_DIR
        step = step.split("/", 1)[1]
    if not slash or not NAME.fullmatch(name) or not STEP.fullmatch(step):
        raise ValueError("请选择一个已保存的 SmolVLA checkpoint")
    path = folder / step
    if path.parent.is_symlink() or path.is_symlink() or not all(
        (path / item).is_file() and not (path / item).is_symlink()
        for item in (CHECKPOINT_META, "config.json", "model.safetensors")
    ):
        raise ValueError("该 SmolVLA checkpoint 不存在或尚未保存完成")
    metadata = json.loads((path / CHECKPOINT_META).read_text(encoding="utf-8"))
    if (not isinstance(metadata, dict) or metadata.get("schema_version") != 1
            or metadata.get("action_representation") != "bpx_absolute18"
            or metadata.get("output_shape") != [30, 23] or metadata.get("step") != int(step)):
        raise ValueError("该 checkpoint 的动作契约或步数不匹配")
    return path


class Controller:
    def __init__(self, store, release, logs, *, popen=subprocess.Popen):
        self.store, self.release, self.logs = store, release, logs
        self.root = store / SUBDIR
        self._popen = popen
        self._lock = threading.Lock()
        self._job = None
        self._last_trajectory = None
        self._closing = False

    def checkpoints(self):
        if not self.root.is_dir():
            return []
        result = []
        for experiment in sorted(self.root.iterdir()):
            if not NAME.fullmatch(experiment.name) or experiment.is_symlink() or not experiment.is_dir():
                continue
            for step in checkpoint_dirs(experiment):
                key = step.relative_to(self.root).as_posix()
                if not STEP.fullmatch(step.name):
                    continue
                try:
                    public_checkpoint(self.root, key)
                except (OSError, ValueError):
                    continue
                result.append((experiment.name, int(step.name), key))
        return [key for _, _, key in sorted(result, key=lambda item: (item[0], -item[1]))]

    def monitor_file(self, name, file):
        if not NAME.fullmatch(name) or file not in (*PLOTS, "progress.json", "validation_summary.json", "preview.json", "last_quad.json"):
            raise ValueError("Invalid monitor path")
        path = self.root / name / "monitoring" / file
        if any(p.is_symlink() for p in (path.parent.parent, path.parent, path)):
            raise ValueError("Invalid monitor directory")
        return path

    def trajectory_episodes(self):
        try:
            return heldout_episodes(inspect_release(
                self.release / REPO_ID, self.release / "reports/validation_split.json", verify_files=False))
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError(f"验证集元数据不完整：{exc}") from exc

    def trajectory_file(self, run, report, file):
        if not NAME.fullmatch(run) or not TRAJECTORY.fullmatch(report) or file not in TRAJECTORY_TYPES:
            raise ValueError("Invalid trajectory path")
        path = self.root / run / report / file
        if any(p.is_symlink() for p in (path, path.parent, path.parent.parent, self.root)):
            raise ValueError("Invalid trajectory directory")
        return path

    def experiments(self):
        result = {}
        if not self.root.is_dir():
            return result
        for run in self.root.iterdir():
            if not NAME.fullmatch(run.name) or run.is_symlink() or not run.is_dir():
                continue
            try:
                info = (run / "run.json")
                if not info.is_file() or info.is_symlink():
                    continue
                meta = json.loads(info.read_text(encoding="utf-8"))
                item = {key: meta.get(key) for key in ("batch_size", "steps", "workers", "eval_every", "eval_samples", "save_every")}
                item["method"] = meta.get("method", "baseline")
                item["paired_smoke"] = meta.get("paired_smoke", False)
                try:
                    item["resume_step"] = int(latest_checkpoint(run).name)
                except ValueError:
                    item["resume_step"] = None
                for key in ("progress", "validation_summary", "preview", "last_quad"):
                    path = self.monitor_file(run.name, key + ".json")
                    if path.is_file():
                        item[key] = json.loads(path.read_text(encoding="utf-8"))
                item["plots"] = [file for file in PLOTS if self.monitor_file(run.name, file).is_file()]
                result[run.name] = item
            except (OSError, ValueError, AttributeError):
                continue
        return result

    def _launch_options(self, data):
        kind = data.get("kind")
        if kind not in ("check", "smoke", "train", "eval", "trajectory", "serve"):
            raise ValueError("不支持的任务类型")
        if kind != "check":
            if not self.store.is_dir():
                raise ValueError(f"模型盘未挂载：{self.store}")
            base, vlm = pretrained_assets(self.store)
            if not all(path.is_file() for path in (base / "model.safetensors", vlm / "config.json")):
                raise ValueError("公开模型／分词器未准备，请先运行 setup_once.sh")
        gpu = validate_integer(data, "gpu", 0, 63, 2) if kind != "check" else None
        argv = ["--store-root", str(self.store), "train" if kind == "smoke" else kind]
        if kind != "serve":
            argv += ["--release", str(self.release)]
        method = data.get("method", "baseline")
        if method not in METHODS:
            raise ValueError("不支持的 SmolVLA 训练方法")
        if kind in ("check", "smoke", "train") and method != "baseline":
            argv += ["--method", method]
        artifact = None
        if kind in ("smoke", "train"):
            if kind == "smoke":
                name = f"smoke_{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
                steps, batch, workers, save = 2, 2, 0, 2
                interval, samples = 2, 2
                if method != "baseline":
                    steps, batch, save, interval = 4, 8, 4, 4
                    argv.append("--paired-smoke")
            else:
                name = data.get("name")
                if not isinstance(name, str) or not NAME.fullmatch(name):
                    raise ValueError("请填写实验名，只允许字母、数字、下划线、点和连字符")
                steps = validate_integer(data, "steps", 1, 1_000_000, 10000)
                batch = validate_integer(data, "batch", 1, 256, 4)
                workers = validate_integer(data, "workers", 0, 64, 4)
                save = validate_integer(data, "save", 1, 1_000_000, 2000)
                interval = validate_integer(data, "interval", 1, 1_000_000, 250)
                samples = validate_integer(data, "eval_samples", 1, 512, 24)
                if method != "baseline" and (batch % 4 or steps < 4):
                    raise ValueError("四元组训练要求 BS 为 4 的倍数，至少训练 4 步")
            artifact = self.root / name
            if kind == "train" and data.get("resume") is True:
                if artifact.is_symlink() or not artifact.is_dir():
                    raise ValueError("原实验目录不存在")
                latest = latest_checkpoint(artifact)
                public_checkpoint(self.root, latest.relative_to(self.root).as_posix())
                if steps <= int(latest.name):
                    raise ValueError(f"续训总步数需大于 {int(latest.name)}")
                original = json.loads((latest / CHECKPOINT_META).read_text(encoding="utf-8"))
                if original.get("method", "baseline") != method or original.get("paired_smoke"):
                    raise ValueError("续训不能切换训练方法，也不能从四元组预检续训")
                if (batch, interval, samples) != (original["batch_size"], original["eval_every"], original["eval_samples"]):
                    raise ValueError("续训必须保持原实验的 BS、验证间隔和固定样本数")
                argv += ["--resume", "--seed", str(original["seed"])]
            elif artifact.exists() or artifact.is_symlink():
                raise ValueError(f"实验名已存在，不覆盖：{artifact}")
            argv += ["--name", name, "--steps", str(steps), "--batch-size", str(batch),
                     "--workers", str(workers), "--save-every", str(save),
                     "--eval-every", str(interval), "--eval-samples", str(samples)]
        if kind in ("eval", "trajectory", "serve"):
            checkpoint = public_checkpoint(self.root, data.get("checkpoint"))
            argv += ["--checkpoint", str(checkpoint)]
            run = checkpoint.parent.parent if checkpoint.parent.name == BEST_DIR else checkpoint.parent
            if kind == "eval":
                samples = validate_integer(data, "samples", 1, 256, 8)
                artifact = run / f"heldout_{checkpoint.name}_{secrets.token_hex(4)}.json"
                argv += ["--samples-per-episode", str(samples), "--output", str(artifact)]
            elif kind == "trajectory":
                episode = validate_integer(data, "episode", 0, 1_000_000, None)
                stride = validate_integer(data, "stride", 1, HORIZON, HORIZON)
                if episode not in {row["episode"] for row in self.trajectory_episodes()}:
                    raise ValueError("请选择划分清单中的验证 episode")
                artifact = run / f"trajectory_{checkpoint.name}_ep{episode}_{secrets.token_hex(4)}"
                argv += ["--episode", str(episode), "--stride", str(stride), "--output", str(artifact)]
            else:
                if data.get("confirm_robot_idle") is not True:
                    raise ValueError("启动前须确认工控机策略已停用")
                # Binding without listening is a read-only availability check; do not
                # send requests or stop another policy service.
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    if os.name == "posix":
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    elif hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    try:
                        probe.bind(("0.0.0.0", POLICY_PORT))
                    except OSError as exc:
                        raise ValueError("23789 不可用；先从原控制台停止占用端口的推理服务") from exc
                smooth = data.get("bpx_smooth_actions", True)
                if type(smooth) is not bool:
                    raise ValueError("bpx_smooth_actions 必须是布尔值")
                argv.append("--bpx-smooth-actions" if smooth else "--no-bpx-smooth-actions")
                argv += ["--host", "0.0.0.0", "--port", str(POLICY_PORT)]
        return kind, gpu, argv, artifact

    def start(self, data):
        with self._lock:
            if self._closing or self._job and self._job["proc"].poll() is None:
                raise ValueError("已有任务运行，此控制台同一时刻只运行一个任务")
            kind, gpu, argv, artifact = self._launch_options(data)
            ident = f"{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(4)}"
            self.logs.mkdir(parents=True, exist_ok=True, mode=0o700)
            log = self.logs / f"{ident}_{kind}.log"
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
                       PYTHONPATH=os.pathsep.join(map(str, (WORKSPACE, WORKSPACE / "src", WORKSPACE / "packages/openpi-client/src"))))
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env.pop("PYTHONHOME", None)
            display = (f"CUDA_VISIBLE_DEVICES={gpu} " if gpu is not None else "") + shlex.join(
                ["bash", "smolvla_bpx/run.sh", *argv]
            )
            with log.open("xb") as stream:
                stream.write((display + "\n\n").encode())
                stream.flush()
                proc = self._popen([sys.executable, "-u", "-m", "smolvla_bpx.cli", *argv], cwd=WORKSPACE, env=env,
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=(os.name == "posix"))
            self._job = {"id": ident, "kind": kind, "command": display, "artifact": str(artifact or ""),
                         "proc": proc, "log": log, "stop_requested": False, "ready": False}

    @staticmethod
    def _stop_process(proc):
        if proc.poll() is not None:
            return
        def send(sig):
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, sig)
                elif sig == signal.SIGTERM:
                    proc.terminate()
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
        send(signal.SIGTERM)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                send(getattr(signal, "SIGKILL", signal.SIGTERM))

    def stop(self, data):
        with self._lock:
            job = self._job
            if not job or data.get("id") != job["id"] or job["proc"].poll() is not None:
                raise ValueError("没有匹配的运行中任务")
            if job["stop_requested"]:
                return
            job["stop_requested"] = True
            threading.Thread(target=self._stop_process, args=(job["proc"],), daemon=True).start()

    def close(self):
        with self._lock:
            self._closing = True
            proc = self._job["proc"] if self._job else None
        if proc is not None:
            self._stop_process(proc)

    def state(self):
        with self._lock:
            job = self._job
            result = None
            if job:
                code = job["proc"].poll()
                status = ("stopping" if code is None else "stopped") if job["stop_requested"] else (
                    "running" if code is None else "completed" if code == 0 else "failed")
                try:
                    with job["log"].open("rb") as stream:
                        stream.seek(max(0, job["log"].stat().st_size - 24000))
                        tail = stream.read(24000).decode("utf-8", errors="replace")
                except OSError:
                    tail = ""
                if job["kind"] == "serve" and "server listening on 0.0.0.0:23789" in tail:
                    job["ready"] = True
                result = {k: job[k] for k in ("id", "kind", "command", "artifact")}
                result.update(status=status, exit_code=code, log=tail, log_path=str(job["log"]),
                              serving=job["ready"] and status == "running")
                if job["kind"] == "trajectory" and code == 0:
                    output = Path(job["artifact"])
                    if (output / ARTIFACTS[0]).is_file():
                        self._last_trajectory = {"url": f"/trajectories/{output.parent.name}/{output.name}",
                                                 "path": str(output)}
            last_trajectory = self._last_trajectory
        base, vlm = pretrained_assets(self.store)
        return {"job": result, "last_trajectory": last_trajectory, "checkpoints": self.checkpoints(),
                "experiments": self.experiments(),
                "models": str(self.root), "release": str(self.release),
                "assets": all(path.is_file() for path in (base / "model.safetensors", vlm / "config.json"))}


class Requests(BaseHTTPRequestHandler):
    def reply(self, status, data, *, content_type="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type if content_type == "image/png" else content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def host_ok(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.host_ok():
            return self.reply(403, {"error": "请通过本地 127.0.0.1 地址访问"})
        path = urlsplit(self.path).path
        if path == "/":
            return self.reply(200, self.server.page, content_type="text/html")
        if path.startswith("/plots/"):
            parts = path.split("/")
            if len(parts) == 4 and parts[-1] in PLOTS:
                try:
                    image = self.server.controller.monitor_file(parts[2], parts[3]).read_bytes()
                    return self.reply(200, image, content_type="image/png")
                except (OSError, ValueError):
                    pass
            return self.reply(404, {"error": "未找到训练图表"})
        if path.startswith("/trajectories/"):
            parts = path.split("/")
            if len(parts) == 5 and parts[-1] in TRAJECTORY_TYPES:
                try:
                    filename = self.server.controller.trajectory_file(*parts[2:])
                    return self.reply(200, filename.read_bytes(), content_type=TRAJECTORY_TYPES[parts[-1]])
                except (OSError, ValueError):
                    pass
            return self.reply(404, {"error": "未找到回放文件"})
        if path == "/api/trajectory-episodes":
            try:
                return self.reply(200, {"episodes": self.server.controller.trajectory_episodes()})
            except (OSError, ValueError) as exc:
                return self.reply(409, {"error": f"无法读取验证 episode：{exc}"})
        if path == "/api/state":
            try:
                state = self.server.controller.state()
            except OSError as exc:
                return self.reply(409, {"error": str(exc)})
            return self.reply(200, {**state, "token": self.server.token})
        return self.reply(404, {"error": "页面不存在"})

    def do_POST(self):
        origin = self.headers.get("Origin")
        if (not self.host_ok() or origin != f"http://127.0.0.1:{self.server.server_port}"
                or not hmac.compare_digest(self.headers.get("X-Console-Token", "").encode(), self.server.token.encode())):
            return self.reply(403, {"error": "请从本控制台发起操作"})
        path = urlsplit(self.path).path
        handler = {"/api/start": self.server.controller.start, "/api/stop": self.server.controller.stop}.get(path)
        if handler is None:
            return self.reply(404, {"error": "操作不存在"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("无效请求长度")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("请求必须为 JSON 对象")
            handler(data)
        except (OSError, ValueError) as exc:
            return self.reply(409, {"error": str(exc)})
        return self.reply(202, {"ok": True})

    def log_message(self, *args):
        pass  # Avoid filling the terminal with every polling request.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8867)
    parser.add_argument("--store-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--release", type=Path, default=RELEASE)
    default_state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "bpx-smolvla"
    parser.add_argument("--state-dir", type=Path, default=default_state)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.port in (8866, POLICY_PORT):
        parser.error("控制台端口须与 BPX 工作台及推理端口不同")
    controller = Controller(*(item.expanduser().resolve() for item in (args.store_root, args.release, args.state_dir)))
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Requests) as server:
            server.controller, server.token = controller, secrets.token_urlsafe(24)
            server.page = (HERE / "console.html").read_bytes()
            print(f"SmolVLA 控制台：http://127.0.0.1:{args.port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.close()


if __name__ == "__main__":
    main()
