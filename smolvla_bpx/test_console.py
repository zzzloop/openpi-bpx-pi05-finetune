"""Verify the standalone console without model weights, GPUs or a robot."""

from contextlib import closing
import http.client
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
from unittest.mock import Mock

import pytest

from smolvla_bpx import console
from smolvla_bpx.monitoring import STATE_FILE
from smolvla_bpx.policy import CHECKPOINT_META, pretrained_assets


def prepared(tmp_path, launcher=Mock):
    store = tmp_path / "ckpts"
    base, vlm = pretrained_assets(store)
    for path in (base / "model.safetensors", vlm / "config.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return console.Controller(store, tmp_path / "release", tmp_path / "logs", popen=launcher())


def add_checkpoint(root, experiment="smoke", step="000002"):
    path = root / experiment / step
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").touch()
    (path / CHECKPOINT_META).write_text(json.dumps(
        {"schema_version": 1, "action_representation": "bpx_absolute18", "output_shape": [30, 23], "step": int(step)}
    ), encoding="utf-8")
    return f"{experiment}/{step}", path


def test_console_dispatch_only_runs_the_isolated_cli(tmp_path):
    controller = prepared(tmp_path)
    controller._popen.return_value.poll.return_value = None
    controller.start({"kind": "smoke", "gpu": 2})
    job = controller.state()["job"]
    args, = controller._popen.call_args.args
    assert args[1:4] == ["-u", "-m", "smolvla_bpx.cli"]
    assert args[args.index("--steps")+1] == "2"
    assert controller._popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert job["kind"] == "smoke" and job["status"] == "running"
    assert Path(job["log_path"]).is_file()
    with pytest.raises(ValueError, match="已有任务"):
        controller.start({"kind": "check"})
    with pytest.raises(ValueError, match="没有匹配"):
        controller.stop({"id": "other"})


def test_checkpoint_allowlist_overwrite_and_robot_confirmation(tmp_path, monkeypatch):
    controller = prepared(tmp_path)
    key, path = add_checkpoint(controller.root)
    (path.parent / "000050").mkdir()  # A partial model is never selectable.
    assert controller.checkpoints() == [key]
    with pytest.raises(ValueError, match="请选择"):
        controller._launch_options({"kind": "eval", "checkpoint": "../000002"})
    with pytest.raises(ValueError, match="已存在"):
        controller._launch_options({"kind": "train", "name": "smoke"})
    with pytest.raises(ValueError, match="策略已停用"):
        controller._launch_options({"kind": "serve", "checkpoint": key})
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        monkeypatch.setattr(console, "POLICY_PORT", occupied.getsockname()[1])
        with pytest.raises(ValueError, match="23789 不可用"):
            controller.start({"kind": "serve", "checkpoint": key, "confirm_robot_idle": True})
        controller._popen.assert_not_called()
    _, _, args, report = controller._launch_options({"kind": "eval", "checkpoint": key})
    assert "--output" in args and report.parent == path.parent
    _, _, args, _ = controller._launch_options({"kind": "serve", "checkpoint": key, "confirm_robot_idle": True})
    assert args[-4:] == ["--host", "0.0.0.0", "--port", str(console.POLICY_PORT)]
    assert args.count("--bpx-smooth-actions") == 1
    _, _, args, _ = controller._launch_options({"kind": "serve", "checkpoint": key, "confirm_robot_idle": True,
                                              "bpx_smooth_actions": True})
    assert args.count("--bpx-smooth-actions") == 1
    _, _, args, _ = controller._launch_options({"kind": "serve", "checkpoint": key, "confirm_robot_idle": True,
                                              "bpx_smooth_actions": False})
    assert "--no-bpx-smooth-actions" in args and "--bpx-smooth-actions" not in args


def test_stop_targets_only_the_controller_job(tmp_path):
    controller = prepared(tmp_path)
    controller._popen.return_value.poll.return_value = None
    controller.start({"kind": "check"})
    job = controller.state()["job"]
    called = threading.Event()
    signaled = []

    def record_stop(proc):
        signaled.append(proc)
        called.set()

    controller._stop_process = record_stop
    controller.stop({"id": job["id"]})
    assert called.wait(timeout=2)
    assert signaled == [controller._popen.return_value]
    assert controller.state()["job"]["status"] == "stopping"


def test_training_ui_and_resume_share_a_fixed_validation_protocol(tmp_path):
    controller = prepared(tmp_path)
    data = {"kind": "train", "name": "large", "batch": 144, "workers": 32, "steps": 1667,
            "interval": 100, "eval_samples": 24, "save": 500}
    _, _, argv, _ = controller._launch_options(data)
    assert argv[argv.index("--batch-size") + 1] == "144"
    assert argv[argv.index("--workers") + 1] == "32"
    assert argv[argv.index("--eval-every") + 1] == "100"
    assert "--resume" not in argv
    key, path = add_checkpoint(controller.root, "large", "000500")
    meta_path = path / CHECKPOINT_META
    info = {**json.loads(meta_path.read_text()), "batch_size": 144, "eval_every": 100, "eval_samples": 24, "seed": 42}
    meta_path.write_text(json.dumps(info))
    (path.parent / "run.json").write_text(json.dumps(info))
    assert key in controller.checkpoints()
    assert controller.experiments()["large"]["resume_step"] is None
    with pytest.raises(ValueError, match="旧版"):
        controller._launch_options({**data, "resume": True})
    (path / STATE_FILE).touch()
    assert controller.experiments()["large"]["resume_step"] == 500
    _, _, argv, _ = controller._launch_options({**data, "resume": True})
    assert "--resume" in argv and argv[argv.index("--seed") + 1] == "42"
    with pytest.raises(ValueError, match="保持原实验"):
        controller._launch_options({**data, "resume": True, "batch": 4})
    with pytest.raises(ValueError, match="总步数"):
        controller._launch_options({**data, "resume": True, "steps": 500})
    with pytest.raises(ValueError, match="训练方法"):
        controller._launch_options({**data, "resume": True, "method": "qdfm"})


def test_paired_methods_validate_recipe_and_exercise_the_fourth_update(tmp_path):
    controller = prepared(tmp_path)
    for method in ("matched_cfm", "qdfm"):
        for kind in ("check", "smoke", "train"):
            _, _, argv, _ = controller._launch_options(
                {"kind": kind, "method": method, "name": "fresh", "batch": 144, "workers": 32})
            assert argv[argv.index("--method") + 1] == method
            if kind == "smoke":
                assert "--paired-smoke" in argv
                assert argv[argv.index("--steps") + 1] == "4"
                assert argv[argv.index("--batch-size") + 1] == "8"
            if kind == "train":
                assert "--paired-smoke" not in argv
                assert argv[argv.index("--batch-size") + 1] == "144"
        with pytest.raises(ValueError, match="倍数"):
            controller._launch_options({"kind": "train", "method": method, "name": "fresh", "batch": 145})
    with pytest.raises(ValueError, match="不支持"):
        controller._launch_options({"kind": "train", "method": "typo"})


def test_off_cycle_winner_can_replay_and_resume(tmp_path):
    controller = prepared(tmp_path)
    _, path = add_checkpoint(controller.root, "new", "003000")
    meta = path / CHECKPOINT_META
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "batch_size": 72, "eval_every": 250,
                                "eval_samples": 24, "seed": 42, "save_reason": "validation_best"}))
    (path / STATE_FILE).touch()
    parent = path.parent / "validation_best"
    parent.mkdir()
    path.rename(parent / path.name)
    key = "new/validation_best/003000"
    assert controller.checkpoints() == [key]
    _, _, argv, report = controller._launch_options({"kind": "eval", "checkpoint": key})
    assert argv[argv.index("--checkpoint") + 1] == str(parent / path.name)
    assert report.parent == path.parent
    _, _, argv, _ = controller._launch_options({"kind": "train", "name": "new", "resume": True,
                                               "batch": 72, "steps": 8000})
    assert "--resume" in argv
    with pytest.raises(ValueError):
        console.public_checkpoint(controller.root, "new/validation_best/../003000")


def test_trajectory_uses_a_heldout_episode_and_an_experiment_scoped_output(tmp_path):
    controller = prepared(tmp_path)
    key, checkpoint = add_checkpoint(controller.root)
    controller.trajectory_episodes = lambda: [{"episode": 228, "frames": 65, "tasks": ["test"]}]
    options = {"kind": "trajectory", "checkpoint": key, "episode": 228, "stride": 15, "gpu": 3}
    kind, gpu, argv, artifact = controller._launch_options(options)
    assert kind == "trajectory" and gpu == 3
    assert argv[2] == "trajectory" and "--host" not in argv
    assert argv[argv.index("--episode") + 1] == "228"
    assert argv[argv.index("--stride") + 1] == "15"
    assert artifact.parent == checkpoint.parent
    assert console.TRAJECTORY.fullmatch(artifact.name)
    assert controller.trajectory_file(artifact.parent.name, artifact.name, "trajectory.png") == artifact / "trajectory.png"
    with pytest.raises(ValueError, match="验证 episode"):
        controller._launch_options({**options, "episode": 229})
    with pytest.raises(ValueError, match="stride"):
        controller._launch_options({**options, "stride": 31})


def test_http_isolated_status_and_csrf_guard(tmp_path):
    controller = prepared(tmp_path)
    controller._popen.return_value.poll.return_value = 0
    with ThreadingHTTPServer(("127.0.0.1", 0), console.Requests) as web:
        web.controller, web.token = controller, "test-token"
        web.page = (console.HERE / "console.html").read_bytes()
        server_thread = threading.Thread(target=web.serve_forever, daemon=True)
        server_thread.start()
        host = f"127.0.0.1:{web.server_port}"

        def query(method, path, headers=None, body=None):
            with closing(http.client.HTTPConnection(host, timeout=3)) as client:
                client.request(method, path, headers=headers or {}, body=body)
                reply = client.getresponse()
                return reply.status, reply.read()

        try:
            code, body = query("GET", "/")
            assert code == 200 and "SmolVLA 对照控制台" in body.decode()
            assert "载入续训设置" in body.decode()
            assert "绘制动作轨迹" in body.decode()
            key, path = add_checkpoint(controller.root)
            folder = path.parent / "monitoring"
            folder.mkdir()
            (path.parent / "run.json").write_text("{}")
            (folder / "validation_summary.json").write_text('{"best_step":2}')
            (folder / "generalization_latest.png").write_bytes(b"png")
            assert query("GET", "/plots/smoke/generalization_latest.png?v=1") == (200, b"png")
            assert query("GET", "/plots/smoke/validation_summary.json")[0] == 404
            assert query("GET", "/plots/../generalization_latest.png")[0] == 404
            assert query("GET", "/api/state", {"Host": "raw.example"})[0] == 403
            code, body = query("GET", "/api/state")
            assert code == 200 and json.loads(body)["token"] == web.token
            assert json.loads(body)["experiments"]["smoke"]["validation_summary"]["best_step"] == 2
            headers = {"Origin": f"http://{host}", "X-Console-Token": web.token}
            assert query("POST", "/api/start", {}, '{"kind":"check"}')[0] == 403
            assert query("POST", "/api/start", headers, '{"kind":"check"}')[0] == 202
            assert controller.state()["job"]["status"] == "completed"
            controller.trajectory_episodes = lambda: [{"episode": 228, "frames": 65, "tasks": ["test"]}]
            assert json.loads(query("GET", "/api/trajectory-episodes")[1])["episodes"][0]["episode"] == 228
            assert query("POST", "/api/start", headers,
                         json.dumps({"kind": "trajectory", "checkpoint": key, "episode": 228}))[0] == 202
            output = Path(controller.state()["job"]["artifact"])
            output.mkdir()
            (output / "trajectory.png").write_bytes(b"image")
            (output / "trajectory.csv").write_bytes(b"frame")
            (output / "not-public.txt").write_bytes(b"private")
            url = json.loads(query("GET", "/api/state")[1])["last_trajectory"]["url"]
            assert query("GET", url + "/trajectory.png") == (200, b"image")
            assert query("GET", url + "/trajectory.csv") == (200, b"frame")
            assert query("GET", url + "/not-public.txt")[0] == 404
            assert query("GET", url.replace("/smoke/", "/../") + "/trajectory.png")[0] == 404
        finally:
            web.shutdown()
            server_thread.join(2)
