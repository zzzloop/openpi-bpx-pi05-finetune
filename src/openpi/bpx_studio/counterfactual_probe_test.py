"""CPU tests for paired artifacts, input contracts, and Studio dispatch."""

import json
from pathlib import Path

import numpy as np
import pytest

from openpi.bpx_studio import counterfactual_probe as probe
from openpi.policies import bpx_constants as bpx


def _observation(pixel=30):
    return {"qpos": np.zeros(18, dtype=np.float32),
            "images": {key: np.full(bpx.BPX_SOURCE_IMAGE_SHAPE, pixel, np.uint8) for key in bpx.BPX_IMAGE_KEYS}}


def test_snapshot_requires_complete_model_inputs(tmp_path):
    obs = _observation()
    path = tmp_path / "o.npz"
    np.savez(path, qpos=obs["qpos"], **obs["images"])
    np.testing.assert_array_equal(probe.snapshot(path)["images"]["left_eye"], obs["images"]["left_eye"])
    with pytest.raises(ValueError, match="qpos"):
        probe.validate_observation({**obs, "qpos": np.zeros(10)})
    bad = tmp_path / "bad.npz"
    np.savez(bad, qpos=obs["qpos"], left_eye=np.asarray(["untrusted"], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        probe.snapshot(bad)


def test_figures_share_color_scale_and_preserve_axis_order(tmp_path):
    rng = np.random.default_rng(42)
    maps = rng.random((2, 2, 2, 16, 16), dtype=np.float32)
    actions = rng.random((2, 2, 2, 30, 18), dtype=np.float32)
    noise = rng.standard_normal((30, 32))
    output = tmp_path / "result"
    prompts = ("Pick blue.", "Pick white.")
    probe.write_figures(output, [_observation(), _observation(90)], prompts, noise, maps, actions,
                        np.full((2, 2, 2), 3), {"seed": 42})
    assert {p.name for p in output.iterdir()} == set(probe.FIGURE_FILES)
    assert (output / "attention.png").read_bytes().startswith(b"\x89PNG")
    assert (output / "action_forks.png").read_bytes().startswith(b"\x89PNG")
    report = json.loads((output / "fig4.json").read_text(encoding="utf-8"))
    assert report["prompts"] == list(prompts)
    assert report["shared_heat_scale"] == [0., float(maps.max())]
    with np.load(output / "fig4_arrays.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["predicted_action"], actions)
        np.testing.assert_array_equal(data["attention"], maps)
        np.testing.assert_array_equal(data["shared_noise"], noise)
        np.testing.assert_array_equal(data["left_eye_rgb"][:, 0, 0, 0], [30, 90])


def test_fig4_route_matches_checkpoint_roles_and_serves_only_expected_files(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from openpi.bpx_studio import api

    root = tmp_path / "weights"
    checkpoints = []
    ablation_config = "pi05_bpx_cf_no_cad"
    for config in (probe.BASE_CONFIG, probe.QUAD_DIFF_CONFIG, ablation_config):
        cp = root / config / "run" / "100"
        (cp / "params").mkdir(parents=True)
        (cp / "assets").mkdir()
        checkpoints.append(str(cp))
    source = tmp_path / "source"
    (source / "meta").mkdir(parents=True)
    (source / "meta/info.json").write_text("{}")
    state = tmp_path / "state"
    output = state / "counterfactual_probes" / "result"
    output.mkdir(parents=True)
    (output / "attention.png").write_bytes(b"png")
    monkeypatch.setattr(api.JobManager, "start", lambda self, kind, spec: {"kind": kind, "cmd": list(spec.argv)})
    monkeypatch.setattr(api.JobManager, "counterfactual_probe_directory", lambda self, job: output if job == "valid" else source)
    project = Path(__file__).resolve().parents[3]
    with TestClient(api.create_app(state_dir=state, project_root=project, data_root=tmp_path)) as client:
        values = {"checkpoint_root": str(root), "naive": checkpoints[0], "qdfm": checkpoints[1], "dataset": str(source),
                  "oa_episode": 4, "ob_episode": 8, "oa_frame": 3, "l1": "Pick blue.", "l2": "Pick white."}
        response = client.post("/api/jobs/counterfactual-probe", json=values)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["kind"] == "counterfactual_probe" and "--port" not in result["cmd"]
        assert "--l2=Pick white." in result["cmd"] and result["cmd"][result["cmd"].index("--oa-frame") + 1] == "3"
        ablation = client.post("/api/jobs/counterfactual-probe", json={**values, "qdfm": checkpoints[2]})
        assert ablation.status_code == 200, ablation.text
        command = ablation.json()["cmd"]
        assert command[command.index("--qdfm-config") + 1] == ablation_config
        assert client.post("/api/jobs/counterfactual-probe", json={**values, "qdfm": checkpoints[0]}).status_code == 422
        assert client.post("/api/jobs/counterfactual-probe", json={**values, "ob_episode": 4}).status_code == 422
        assert client.get("/api/jobs/valid/fig4/attention.png").content == b"png"
        assert client.get("/api/jobs/valid/fig4/other.txt").status_code == 404
        assert client.get("/api/jobs/invalid/fig4/attention.png").status_code == 404
