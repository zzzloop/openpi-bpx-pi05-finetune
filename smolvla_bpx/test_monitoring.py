"""CPU-only end-to-end smoke test with a tiny stochastic policy and synthetic windows."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from smolvla_bpx import cli
from smolvla_bpx import monitoring as monitor
from smolvla_bpx.dataset import ACTION, CAMERAS, STATE

try:
    import torch
except ImportError:
    torch = None


def release():
    return SimpleNamespace(root=Path("sample"), info={"fps": 30}, split_sha256="fixed", metadata_sha256="meta",
                           episodes=[{"length": 37}, {"length": 41}, {"length": 40}, {"length": 42}],
                           split={"train_episodes": [0, 2], "validation_episodes": [1, 3]})


class Samples:
    def __init__(self, data, ids):
        self.items = [(i, j) for i in sorted(ids) for j in range(data.episodes[i]["length"])]
        self.stats = {key: {"mean": np.zeros(18), "std": np.ones(18)} for key in (STATE, ACTION)}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        episode, frame = self.items[idx]
        return {"episode_index": episode, "frame_index": frame, "task": "test",
                "action_is_pad": torch.zeros(30, dtype=torch.bool),
                STATE: torch.full((18,), (frame + 1) / 40), ACTION: torch.ones(30, 18),
                **{f"observation.images.{name}": torch.ones(3, 8, 12) for name in CAMERAS}}


def tiny_policy(source, vlm, stats, device, *, warm_start):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.param = torch.nn.Parameter(torch.tensor(.5))
            self.config = SimpleNamespace(
                optimizer_grad_clip_norm=1.,
                get_optimizer_preset=lambda: SimpleNamespace(build=lambda params: torch.optim.AdamW(params, lr=.02)),
                get_scheduler_preset=lambda: SimpleNamespace(
                    build=lambda opt, steps: torch.optim.lr_scheduler.StepLR(opt, 3, gamma=.9)))

        def get_optim_params(self):
            return self.parameters()

        def forward(self, batch):
            return (self.param * batch[STATE] + torch.randn_like(batch[STATE]) - 1).square().mean(), {}

        def save_pretrained(self, path):
            path.mkdir()
            torch.save(self.state_dict(), path / "model.safetensors")
            (path / "config.json").write_text("{}")

    model = Tiny()
    if not warm_start:
        model.load_state_dict(torch.load(source / "model.safetensors", weights_only=True))
    return model


class MonitoringTest(unittest.TestCase):
    def test_fixed_windows_and_warning(self):
        data = release()
        plan = monitor.protocol(data, 4, 42, 2, 10)
        self.assertEqual(plan, monitor.protocol(data, 4, 42, 2, 10))
        for side in ("train", "validation"):
            rows = plan[side]
            self.assertEqual({r["episode"] for r in rows}, set(data.split[side + "_episodes"]))
            for row in rows:
                self.assertLessEqual(row["frame"] + 30, data.episodes[row["episode"]]["length"])
        records = [{"step": i, "val_loss": x, "train_eval_loss": 1 / i}
                   for i, x in enumerate((.5, .1, .2, .3), 1)]
        self.assertEqual(monitor.summary(records)["best_step"], 2)
        self.assertTrue(monitor.summary(records)["warning"])
        self.assertFalse(monitor.summary(records[:1])["warning"])

    @unittest.skipIf(torch is None, "requires PyTorch CPU")
    def test_fixed_eval_is_repeatable_and_does_not_advance_training_rng(self):
        data = release()
        plan = monitor.protocol(data, 5, 97, 2, 10)
        model = tiny_policy(None, None, None, "cpu", warm_start=True)
        datasets = {key: Samples(data, data.split[key + "_episodes"]) for key in ("train", "validation")}
        before = torch.get_rng_state()
        first = monitor.compare(model, "cpu", datasets, plan, cli._batch)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertIsNone(model.param.grad)
        self.assertEqual(first, monitor.compare(model, "cpu", datasets, plan, cli._batch))

    @unittest.skipIf(torch is None, "requires PyTorch CPU")
    def test_actual_loop_resume_and_plots(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "make_policy", tiny_policy), \
                patch.object(cli, "open_dataset", Samples), patch.object(cli, "_release", lambda _: release()), \
                patch.object(cli, "version", lambda _: "test"):
            args = SimpleNamespace(store_root=Path(tmp), device="cpu", batch_size=16, steps=8, seed=42, workers=0,
                                   name="full", save_every=3, eval_every=2, eval_samples=3, resume=False)
            cli.train(args)
            root = args.store_root / cli.SUBDIR
            args.name = "resumed"
            original = cli._write_checkpoint

            def interrupt(*params):
                original(*params)
                if params[1] == 3:
                    raise InterruptedError()

            with patch.object(cli, "_write_checkpoint", interrupt), self.assertRaises(InterruptedError):
                cli.train(args)
            run = root / args.name
            with (run / "loss.jsonl").open("a") as log:
                log.write('{"step":4,"loss":')
            args.resume = True
            cli.train(args)
            self.assertEqual((root / "full/loss.jsonl").read_bytes(), (run / "loss.jsonl").read_bytes())
            self.assertEqual((root / "full/monitoring/validation.jsonl").read_bytes(),
                             (run / "monitoring/validation.jsonl").read_bytes())
            self.assertEqual(monitor.latest_checkpoint(run).name, "000008")
            folder = run / "monitoring"
            summary = json.loads((folder / "validation_summary.json").read_text())
            self.assertTrue((run / summary["checkpoint"] / "model.safetensors").is_file())
            self.assertFalse((run / "000002").exists())  # best-only snapshots aren't periodic
            self.assertEqual(sorted(p.name for p in run.iterdir() if p.name.isdigit()), ["000003", "000006", "000008"])
            self.assertTrue(list(run.glob("interrupted-*.jsonl")))
            for image in monitor.PLOTS:
                with Image.open(folder / image) as png:
                    self.assertEqual(png.format, "PNG")
                    png.verify()
            # The injected failure was directly after committing step 3, before its preview.
            sample = json.loads((folder / "samples/000002/sample.json").read_text())
            self.assertEqual(np.shape(sample["action_targets"]), (30, 18))
            self.assertTrue((folder / "samples/000008/camera_views.png").is_file())
            args.steps, args.batch_size = 10, 8
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                cli.train(args)

    @unittest.skipIf(torch is None, "requires PyTorch CPU")
    def test_off_cycle_best_survives_then_rotates_without_removing_periodic_or_legacy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "make_policy", tiny_policy), \
                patch.object(cli, "open_dataset", Samples), patch.object(cli, "_release", lambda _: release()), \
                patch.object(cli, "version", lambda _: "test"):
            args = SimpleNamespace(store_root=Path(tmp), device="cpu", batch_size=4, steps=8, seed=42, workers=0,
                                   name="retention", save_every=4, eval_every=1, eval_samples=2, resume=False)
            run = args.store_root / cli.SUBDIR / args.name
            def metric(value):
                return {"val_loss": value, "train_eval_loss": .01, "gap": value - .01}
            # Stop after the best-only step 2 was saved; it must be independently resumable.
            with patch.object(monitor, "compare", side_effect=[metric(.9), metric(.7), InterruptedError()]), \
                    self.assertRaises(InterruptedError):
                cli.train(args)
            self.assertEqual(monitor.latest_checkpoint(run), run / "validation_best/000002")
            self.assertFalse((run / "validation_best/000001").exists())
            (run / "000001").mkdir()  # old standalone numeric directory, never retire it
            args.resume = True
            with patch.object(monitor, "compare", side_effect=map(metric, [.6, .8, .7, .8, .7, .9])):
                cli.train(args)
            self.assertEqual(sorted(p.name for p in run.iterdir() if p.name.isdigit()), ["000001", "000004", "000008"])
            self.assertEqual([p.name for p in (run / "validation_best").iterdir()], ["000003"])
            summary = json.loads((run / "monitoring/validation_summary.json").read_text())
            self.assertEqual(summary["checkpoint"], "validation_best/000003")
            self.assertEqual(monitor.latest_checkpoint(run).name, "000008")
            # If a new regular checkpoint wins, use it directly without another copy.
            args.steps = 12
            with patch.object(monitor, "compare", side_effect=map(metric, [.9, .8, .7, .4])):
                cli.train(args)
            self.assertEqual(list((run / "validation_best").iterdir()), [])
            summary = json.loads((run / "monitoring/validation_summary.json").read_text())
            self.assertEqual(summary["checkpoint"], "000012")
            self.assertTrue((run / "000004").is_dir())


if __name__ == "__main__":
    unittest.main()
