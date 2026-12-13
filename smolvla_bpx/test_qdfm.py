"""No Hub downloads or robot access: exercise objectives, sampler and layer taps on CPU."""

import itertools
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openpi.training import bpx_counterfactual as cf
from smolvla_bpx import qdfm
from smolvla_bpx import cli
from smolvla_bpx.test_monitoring import Samples

try:
    import torch
except ImportError:
    torch = None


def fixture():
    release = SimpleNamespace(episodes=[{"length": 50}] * 11,
                              split={"old_replay_episodes": [0], "train_episodes": [0, 2, 3, 4, 5, 6, 7, 8, 10]})
    quads = [cf.Quad(str(i), "task", ids, ((0, 20),) * 4, edges, str(i))
             for i, (ids, edges) in enumerate([
                 ((2, 4, 3, 5), (True, True, False, False)), ((10, 7, 8, 6), (False, False, False, True))])]
    return release, quads


class SamplingTest(unittest.TestCase):
    def test_reviewed_manifest_is_required(self):
        data, _ = fixture()
        data.split_path = Path("reports/validation_split.json")
        with self.assertRaisesRegex(ValueError, "reviewed"):
            qdfm.reviewed_quads(data)
        data.split["sampling_protocol"] = cf.REPLAY_PROTOCOL
        data.root = Path("release")
        with patch.object(cf, "bound_quads", return_value=([1], [])) as bind:
            qdfm.reviewed_quads(data)
            bind.assert_called_once_with(Path("reports/quadruples.json"), data.root, data.split_path, require_attention=True)

    def test_pack_36_quads_and_resume_exactly(self):
        release, quads = fixture()
        full = list(qdfm.QuadBatches(release, quads, 144, 42, 0, 20))
        self.assertEqual(len(full), 20)
        self.assertEqual(list(qdfm.QuadBatches(release, quads, 144, 42, 7, 20)), full[7:])
        self.assertEqual(sum(index < 50 for batch in full for index, _ in batch), 432)
        for step, batch in enumerate(full, 1):
            self.assertEqual(len(batch), 144)
            self.assertTrue(all((edge is not None) == (step % 4 == 0) for _, edge in batch))
            if step % 4:
                continue
            for start in range(0, 144, 4):
                group = batch[start:start + 4]
                order = tuple(release.split["train_episodes"][i // 50] for i, _ in group)
                quad = next(q for q in quads if order == q.episodes)
                self.assertEqual({mask for _, mask in group}, {quad.attention})
                self.assertEqual(len({i % 50 for i, _ in group}), 1)

    def test_matches_original_batch4_sampling(self):
        release, quads = fixture()
        original = cf.QuadBatchSampler(quads, release.episodes, release.split["train_episodes"], 73,
                                       old_replay_episodes=[0])
        self.assertEqual(list(qdfm.QuadBatches(release, quads, 4, 73, 0, 21)), list(itertools.islice(original, 21)))
        with self.assertRaises(ValueError):
            qdfm.QuadBatches(release, quads, 6, 73, 0, 21)


def tiny():
    nn = torch.nn

    class StubFlow(nn.Module):
        def __init__(self):
            super().__init__()
            self.action_out_proj = nn.Linear(32, 32)
            self.add_image_special_tokens = False
            self.connector = nn.Identity()
            self.vlm_with_expert = SimpleNamespace(get_vlm_model=lambda: self)
            self.text_model = nn.Module()
            self.text_model.layers = nn.ModuleList()
            for _ in range(3):
                layer = nn.Module()
                layer.self_attn = nn.Module()
                layer.self_attn.q_proj = nn.Linear(8, 8)
                layer.self_attn.k_proj = nn.Linear(8, 4)
                layer.self_attn.head_dim = 4
                self.text_model.layers.append(layer)
            self.text_model.requires_grad_(False)

        def sample_time(self, n, device):
            return torch.rand(n, device=device)

        def sample_noise(self, shape, device):
            return torch.randn(shape, device=device)

        def forward(self, images, image_masks, tokens, lang_mask, state, actions, noise, time):
            self.noise, self.time = noise, time
            hidden = torch.cat([self.connector(image) for image in images] + [state], dim=1)
            for layer in self.text_model.layers:
                layer.self_attn.q_proj(hidden)
                layer.self_attn.k_proj(hidden)
            velocity = self.action_out_proj(time[:, None, None] * noise + (1 - time[:, None, None]) * actions)
            return (velocity - (noise - actions)).square()

    model = StubFlow()
    return SimpleNamespace(
        model=model, config=SimpleNamespace(train_expert_only=True, freeze_vision_encoder=True),
        normalize_inputs=lambda b: b, normalize_targets=lambda b: b,
        prepare_action=lambda b: torch.nn.functional.pad(b["action"], (0, 14)),
        prepare_images=lambda b: (b["images"], [torch.ones(8, dtype=torch.bool)] * 3),
        prepare_state=lambda b: b["state"],
        prepare_language=lambda b: (torch.tensor([[1, 4, 3, 0]] * 8), torch.tensor([[1, 1, 1, 0]] * 8).bool()),
        language_tokenizer=SimpleNamespace(all_special_ids=[0, 1], encode=lambda *_a, **_kw: [3]),
    )


@unittest.skipIf(torch is None, "requires PyTorch CPU")
class ObjectiveTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(57)

    def test_nc_sign_padding_and_group_isolation(self):
        actions = torch.randn(8, 30, 32)
        times = torch.tensor([.25, .75])
        velocity = torch.randn(2, 30, 32).repeat_interleave(4, 0) - actions
        velocity[0, :, 18:] += 1e3
        self.assertLess(qdfm.difference_loss(velocity, actions, times).item(), 1e-10)
        self.assertGreater(qdfm.difference_loss(-velocity, actions, times).item(), 1)
        velocity[4, :, :18] += 1
        self.assertAlmostEqual(qdfm.difference_loss(velocity, actions, times).item(), .375, places=5)

    def test_semantic_swap_masks_and_gradients(self):
        raw = torch.tensor([[1., 0.], [0., 1.], [0., 1.], [1., 0.]], requires_grad=True)
        mask = torch.ones(1, 4, dtype=torch.bool)
        sem, swap = qdfm.attention_loss(raw, mask)
        self.assertLess(sem.item() + swap.item(), 1e-6)
        off = sum(qdfm.attention_loss(raw, ~mask))
        self.assertEqual(torch.autograd.grad(off, raw)[0].abs().sum().item(), 0.)

    def test_gqa_matches_full_softmax_excluding_state_and_padding(self):
        # Three cameras each have 2 patches + two opening and one closing token.
        q, k = torch.randn(2, 20, 16), torch.randn(2, 20, 8)
        lang = torch.tensor([[1, 1, 0], [1, 1, 1]]).bool()
        valid = torch.nn.functional.pad(lang, (15, 2), value=False)
        valid[:, :15] = True
        task = lang.clone()
        task[:, 0] = False
        def rotate(x, pos):
            return x * (pos[:, :, None, None] + 1) / 7
        pos = valid.long().cumsum(1) - 1
        query = rotate(q.view(2, 20, 4, 4), pos).transpose(1, 2)
        key = rotate(k.view(2, 20, 2, 4), pos).repeat_interleave(2, 2).transpose(1, 2)
        logits = (query @ key.transpose(-1, -2)) / 2
        probs = logits.masked_fill(~valid[:, None, None], float("-inf")).softmax(-1)
        expected = (probs[:, :, 15:18, 2:4] * task[:, None, :, None]).sum((1, 2))
        actual = qdfm.text_to_eye(q, k, 4, [2, 2, 2], True, lang, task, rotate)
        torch.testing.assert_close(expected, actual)

    def test_auxiliary_gradients_and_hook_cleanup(self):
        policy = tiny()
        qdfm.enable_text_qk(policy)
        batch = {"images": [torch.randn(8, 5, 8) for _ in range(3)], "state": torch.randn(8, 5, 8),
                 "action": torch.randn(8, 30, 18), "actions_id_pad": torch.zeros(8, 30, dtype=torch.bool),
                 "task": ["red", "blue", "red", "blue"] * 2}
        mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]]).bool().repeat_interleave(4, 0)
        module = "lerobot.policies.smolvla.smolvlm_with_expert"
        with patch.dict(sys.modules, {module: SimpleNamespace(apply_rope=lambda x, _: x)}):
            total, metrics = qdfm.objective(policy, batch, mask, verify=True)
            self.assertAlmostEqual(total.item(), metrics["cfm_loss"] + metrics["nc_dfm_loss"] +
                                   .1 * (metrics["attn_sem_loss"] + metrics["attn_swap_loss"]), places=5)
            total.backward()
            for layer in policy.model.text_model.layers[-2:]:
                self.assertGreater(layer.self_attn.q_proj.weight.grad.norm().item(), 0)
            self.assertIsNone(policy.model.text_model.layers[0].self_attn.q_proj.weight.grad)
            for tensor in (policy.model.noise, policy.model.time):
                self.assertTrue(torch.equal(tensor[:4], tensor[:1].expand_as(tensor[:4])))
                self.assertTrue(torch.equal(tensor[4:], tensor[4:5].expand_as(tensor[4:])))
                self.assertFalse(torch.equal(tensor[0], tensor[4]))
            with patch.object(policy.model, "forward", side_effect=RuntimeError("injected failure")):
                with self.assertRaisesRegex(RuntimeError, "injected failure"):
                    qdfm.objective(policy, batch, mask)
            self.assertFalse(any(m._forward_hooks for m in policy.model.modules()))
            batch["actions_id_pad"][0, -1] = True
            with self.assertRaisesRegex(ValueError, "padded"):
                qdfm.objective(policy, batch, mask)

    def test_training_dispatch_reports_actual_components_and_excludes_validation(self):
        data, quads = fixture()
        data.info, data.metadata_sha256, data.split_sha256 = {"fps": 30}, "test", "fixed"
        data.split.update(quad_manifest_sha256="reviewed", validation_episodes=[1, 9])
        class PairedSamples(Samples):
            def __getitem__(self, idx):
                sample = super().__getitem__(idx)
                sample["task"] = "red" if sample["episode_index"] in {2, 3, 10, 8} else "blue"
                sample["action"] = sample["action"] * (sample["episode_index"] / 10)
                return sample

        class TinyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                stub = tiny()
                self.model = stub.model
                self.config = stub.config
                for field in ("language_tokenizer", "prepare_language", "normalize_inputs", "normalize_targets", "prepare_action"):
                    setattr(self, field, getattr(stub, field))
                self.config.optimizer_grad_clip_norm = 1.
                self.config.get_optimizer_preset = lambda: SimpleNamespace(build=lambda params: torch.optim.SGD(params, lr=.001))
                self.config.get_scheduler_preset = lambda: SimpleNamespace(
                    build=lambda opt, steps: torch.optim.lr_scheduler.StepLR(opt, 3, gamma=.9))
                self.get_optim_params = self.parameters
                self.eval_calls = self.train_calls = 0

            def forward(self, batch):
                if self.training:
                    self.train_calls += 1
                else:
                    self.eval_calls += 1
                    assert not torch.is_grad_enabled()
                return self.model.action_out_proj.weight.square().mean(), {}

            def prepare_images(self, batch):
                return [torch.randn(8, 5, 8) for _ in range(3)], [torch.ones(8, dtype=torch.bool)] * 3

            def prepare_state(self, batch):
                return torch.randn(8, 5, 8)

            def save_pretrained(self, path):
                path.mkdir()
                (path / "config.json").write_text("{}")
                (path / "model.safetensors").touch()

        module = "lerobot.policies.smolvla.smolvlm_with_expert"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {module: SimpleNamespace(apply_rope=lambda x, _: x)}), \
                patch.object(cli, "_release", return_value=data), patch.object(cli, "open_dataset", PairedSamples), \
                patch.object(qdfm, "reviewed_quads", return_value=quads), patch.object(cli, "version", return_value="0.3.3"):
            data.root = Path(tmp)
            for method in ("matched_cfm", "qdfm"):
                model = TinyPolicy()
                args = SimpleNamespace(store_root=Path(tmp), device="cpu", batch_size=8, steps=4, seed=42, workers=0,
                                       name=method, save_every=4, eval_every=4, eval_samples=2, resume=False,
                                       method=method, paired_smoke=True)
                with patch.object(cli, "make_policy", return_value=model):
                    cli.train(args)
                run = data.root / cli.SUBDIR / method
                rows = [json.loads(line) for line in (run / "loss.jsonl").read_text().splitlines()]
                self.assertEqual([row["aligned"] for row in rows], [False] * 3 + [True])
                self.assertEqual(model.train_calls, 3 if method == "qdfm" else 4)
                self.assertEqual(model.eval_calls, 2)
                self.assertEqual(json.loads((run / "000004/bpx_smolvla.json").read_text())["method"], method)
                for key in ("nc_dfm_loss", "attn_sem_loss", "attn_swap_loss"):
                    self.assertTrue(all(row[key] == 0 for row in rows[:3]))
                    self.assertEqual(rows[3][key] > 0, method == "qdfm")


if __name__ == "__main__":
    unittest.main()
