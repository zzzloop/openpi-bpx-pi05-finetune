"""Regression coverage for LAN monitoring and shared pipeline paths."""
import pathlib
import subprocess
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from openpi.bpx_studio import api
from openpi.bpx_studio import commands


def test_gpu_csv_handles_blank_lines_quoted_names_and_bad_rows(monkeypatch):
    monkeypatch.setattr(api.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout='0, "GPU, Test", 100, 200, 50, N/A\n\nbroken\n1, Second, 0, 200, 0, 40\n'))
    result = api._gpu_snapshot()
    assert len(result["gpus"]) == 2
    assert result["gpus"][0]["name"] == "GPU, Test"
    assert result["gpu_error"]


@pytest.mark.parametrize("error", [FileNotFoundError("missing"), subprocess.TimeoutExpired("nvidia-smi", 8)])
def test_gpu_failure_is_explicit(monkeypatch, error):
    def fail(*a, **k):
        raise error
    monkeypatch.setattr(api.subprocess, "run", fail)
    result = api._gpu_snapshot()
    assert result["gpus"] == []
    assert "查询失败" in result["gpu_error"]


def test_custom_checkpoint_root_and_missing_disk_path(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_gpu_snapshot", lambda: {"gpus": [], "gpu_error": "missing"})
    checkpoint = tmp_path / "custom" / "config" / "bpx_v2_humanoid_bs2_v001" / "100"
    (checkpoint / "params").mkdir(parents=True)
    (checkpoint / "assets").mkdir()
    app = api.create_app(state_dir=tmp_path / "state", project_root=tmp_path, data_root=tmp_path / "data")
    with TestClient(app) as client:
        response = client.get("/api/system", params={"path": str(tmp_path / "future" / "checkpoints")})
        assert response.status_code == 200
        assert response.json()["disk"]["path"] == str(tmp_path)
        assert response.json()["gpu_error"] == "missing"
        params = {"checkpoint_root": str(tmp_path / "custom")}
        records = client.get("/api/checkpoints", params=params).json()
        assert records[0]["path"] == str(checkpoint)
        params["config_name"] = "config"
        assert client.get("/api/next-experiment", params=params).json()["experiment_name"].endswith("v002")


def test_checkpoint_discovery_merges_disks_without_repointing_initial_weights(tmp_path, monkeypatch):
    from openpi.bpx_studio.bpx_studio_test import _openpi_root

    project = _openpi_root(tmp_path / "project")
    data_root = tmp_path / "scratch"
    old_root = data_root / "checkpoints"
    new_root = tmp_path / "new_disk" / "pi05_checkpoints"
    custom_root = tmp_path / "custom"
    monkeypatch.setattr(api, "CHECKPOINT_ROOT", str(new_root))
    monkeypatch.setattr(api.JobManager, "start", lambda self, kind, spec: {
        "kind": kind, "argv": list(spec.argv), "env": dict(spec.env)})

    def checkpoint(relative, *, selected=False):
        (relative / "params").mkdir(parents=True)
        (relative / "assets").mkdir()
        if selected:
            (relative / "selection.json").write_text("{}")
        return str(relative)

    config = api.DEFAULT_CONFIG_NAME
    relative = pathlib.Path(config) / "bpx_v2_humanoid_bs2_v001" / "100"
    old = checkpoint(old_root / relative)
    extra = checkpoint(custom_root / "config" / "experiment" / "200")
    app = api.create_app(state_dir=tmp_path / "state", project_root=project, data_root=data_root)
    with TestClient(app) as client:
        defaults = client.get("/api/config").json()
        assert defaults["checkpoint_root"] == str(new_root)
        assert defaults["legacy_checkpoint_root"] == str(old_root)
        assert defaults["stage2_initial_checkpoint"] == str(old_root / api.bpx_counterfactual.INITIAL_CHECKPOINT)
        assert [record["path"] for record in client.get("/api/checkpoints").json()] == [old]

        new = checkpoint(new_root / relative)
        selected = checkpoint(new_root / config / "exp" / "selected_checkpoints" / "200", selected=True)
        best = api.validation_retention.ValidationRetention(new_root / config / "exp", 3)
        best.consider(13000, val_loss=0.02, train_loss=0.01, save=lambda path: checkpoint(path))
        archive, step, slots = api.validation_retention.retained_archives(best.root)[0]
        assert step == 13000 and len(slots) == 2
        checkpoint(best.root / ("14000-" + "a" * 32))  # Never published.
        (new_root / config / "exp" / "300.orbax-checkpoint-tmp" / "params").mkdir(parents=True)
        records = client.get("/api/checkpoints", params={"checkpoint_root": str(new_root)}).json()
        assert len(records) == 4
        assert {r["path"]: r["source_root"] for r in records} == {
            new: str(new_root), selected: str(new_root), old: str(old_root), str(archive): str(new_root),
        }
        label = next(r["experiment_name"] for r in records if r["path"] == str(archive))
        assert "最佳验证 Loss + 最佳验证/训练 Loss 比值" in label
        records = client.get("/api/checkpoints", params={"checkpoint_root": str(custom_root)}).json()
        assert {r["path"] for r in records} == {new, selected, old, extra, str(archive)}
        assert client.get("/api/next-experiment").json()["experiment_name"].endswith("v002")
        for path in (new, old, selected, str(archive)):
            for zero_state in (False, True):
                response = client.post("/api/jobs/serve", json={"openpi_root": str(project), "config_name": config,
                                      "checkpoint_dir": path, "bpx_zero_state": zero_state})
                assert response.status_code == 200, response.text
                assert f"--policy.dir={path}" in response.json()["argv"]


def test_default_clean_path_matches_registered_config(tmp_path):
    import ast
    source = pathlib.Path(__file__).parents[1] / "training" / "config.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    config = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                  and any(k.arg == "name" and isinstance(k.value, ast.Constant)
                          and k.value.value == api.DEFAULT_CONFIG_NAME for k in node.keywords))
    data = next(k.value for k in config.keywords if k.arg == "data")
    repo_id = next(k.value.value for k in data.keywords if k.arg == "repo_id")
    paths = api.default_paths(tmp_path)
    assert pathlib.Path(paths["clean_dataset"]) == pathlib.Path(paths["hf_lerobot_home"]) / repo_id


@pytest.mark.parametrize("helper", [commands._output_path, commands._existing_directory])
def test_empty_paths_are_rejected(helper):
    with pytest.raises(ValueError, match="不能为空"):
        helper(" ", "路径")


def test_existing_experiment_cannot_be_overwritten(tmp_path):
    from openpi.bpx_studio.bpx_studio_test import _openpi_root

    root = _openpi_root(tmp_path / "project")
    checkpoint_root = tmp_path / "checkpoints"
    (checkpoint_root / "config" / "exp").mkdir(parents=True)
    values = dict(openpi_root=str(root), config_name="config", exp_name="exp",
                  checkpoint_base_dir=str(checkpoint_root), batch_size=2, num_train_steps=10,
                  fsdp_devices=2, save_interval=5, keep_period=10, cuda_devices="2,3",
                  memory_fraction=0.96, mode="overwrite")
    with pytest.raises(ValueError, match="实验目录已存在"):
        commands.build_train(values)
    values["mode"] = "resume"
    assert "--resume" in commands.build_train(values).argv


def test_all_job_routes_build_matching_commands(tmp_path, monkeypatch):
    from openpi.bpx_studio.bpx_studio_test import _openpi_root

    root = _openpi_root(tmp_path / "project")
    raw = tmp_path / "raw"
    raw.mkdir()
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text("{}")
    checkpoint = tmp_path / "checkpoints" / "config" / "exp" / "10"
    (checkpoint / "params").mkdir(parents=True)
    (checkpoint / "assets").mkdir()
    monkeypatch.setattr(api.JobManager, "start", lambda self, kind, spec: {
        "kind": kind, "argv": list(spec.argv), "env": dict(spec.env)})
    app = api.create_app(state_dir=tmp_path / "state", project_root=root, data_root=tmp_path)
    common = dict(openpi_root=str(root), config_name="config", hf_lerobot_home=str(raw))
    spike = dict(source_root=str(raw), thresholds_path=str(thresholds),
                 report_path=str(tmp_path / "report.json"), output_root=str(tmp_path / "clean"))
    cases = [
        ("audit", dict(dataset_root=str(raw), report_path=str(tmp_path / "audit.json")), "openpi.bpx_studio.audit"),
        ("spikes/scan", spike, "openpi.bpx_studio.clean_spikes"),
        ("spikes/clean", spike, "--apply"),
        ("normalize", common, "scripts/compute_norm_stats.py"),
        ("export/hdf5", dict(source_root=str(raw), output_root=str(tmp_path / "export")), "openpi.bpx_studio.hdf5_exporter"),
        ("train", dict(**common, exp_name="new", checkpoint_base_dir=str(tmp_path / "checkpoints")), "scripts/train.py"),
        ("serve", dict(openpi_root=str(root), checkpoint_dir=str(checkpoint), config_name="config"), "scripts/serve_policy.py"),
    ]
    with TestClient(app) as client:
        for route, payload, expected in cases:
            response = client.post("/api/jobs/" + route, json=payload)
            assert response.status_code == 200, response.text
            assert expected in response.json()["argv"]
            if route == "serve":
                assert response.json()["argv"].count("--port=23789") == 1
                assert response.json()["env"]["CUDA_VISIBLE_DEVICES"] == "2,3"
                normal_args = response.json()["argv"]
                assert "--bpx-zero-state" not in normal_args
                ablated = client.post("/api/jobs/serve", json={**payload, "bpx_zero_state": True})
                assert ablated.status_code == 200, ablated.text
                ablated_args = ablated.json()["argv"]
                assert ablated_args.count("--bpx-zero-state") == 1
                assert ablated_args.index("--bpx-zero-state") < ablated_args.index("policy:checkpoint")
                assert [arg for arg in ablated_args if arg != "--bpx-zero-state"] == normal_args
            if route in {"normalize", "train"}:
                assert response.json()["env"]["HF_LEROBOT_HOME"] == str(raw)
