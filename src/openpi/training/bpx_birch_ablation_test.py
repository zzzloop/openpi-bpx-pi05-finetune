"""CPU JAX regressions for the Birch ablation objectives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.training import bpx_counterfactual as cf
from openpi.training import bpx_stage2_loss as loss


def test_independent_noise_uses_the_full_pair_target_and_unreduced_variance():
    rng = np.random.default_rng(42)
    actions = jnp.asarray(rng.normal(size=(4, 30, 32)), dtype=jnp.float32)
    noise = jnp.asarray(rng.normal(size=actions.shape), dtype=jnp.float32)
    perfect = noise - actions
    np.testing.assert_allclose(loss.difference_loss(perfect, actions, .6, independent_noise=noise), 0, atol=1e-10)
    assert float(loss.difference_loss(perfect, actions, .6)) > 1
    pairs = rng.normal(size=(1000, 2, 30, 18))
    energy = np.square(pairs[:, 0] - pairs[:, 1]).sum(axis=(1, 2))
    assert np.mean(energy) == pytest.approx(2 * 30 * 18, rel=.025)


@pytest.mark.parametrize("mode", cf.BIRCH_ABLATION_CONFIGS.values())
def test_birch_ablation_changes_only_its_aligned_objective(mode):
    actions = jax.random.normal(jax.random.key(14), (4, 30, 32))
    calls = []

    class Model:
        def counterfactual_velocity(self, _rng, _obs, noisy, time, mask, *, collect_attention=True):
            np.testing.assert_array_equal(time, jnp.repeat(time[0], 4))
            eps = (noisy - (1 - time[:, None, None]) * actions) / time[:, None, None]
            if mode == "ccfa_ind_noise":
                assert all(not np.allclose(eps[i], eps[j]) for i in range(4) for j in range(i))
            else:
                np.testing.assert_allclose(eps, jnp.repeat(eps[:1], 4, axis=0), atol=1e-6)
            assert collect_attention == (mode != "ccfa_no_cad")
            assert (mask is None) == (mode == "ccfa_no_cad")
            calls.append(eps)
            perturbation = jnp.arange(4)[:, None, None] * .25
            return eps - actions + perturbation, jnp.ones((4, 4)) if collect_attention else None

        def compute_loss(self, _rng, _obs, _actions, *, train, shared_augmentation):
            assert train and not shared_augmentation
            return jnp.ones((4, 30))

    extras = {"attention_edges": jnp.ones((4, 4), dtype=bool)}
    if mode != "ccfa_no_cad":
        extras["task_token_mask"] = jnp.ones((4, 4), dtype=bool)
    rng = jax.random.key(39)
    _, total, metrics = loss.objective(Model(), rng, None, actions, extras, mode, aligned=True)
    assert bool(metrics["nc_dfm_loss"] > 0) == (mode != "ccfa_no_qdfm")
    assert bool(metrics["attn_sem_loss"] > 0) == (mode != "ccfa_no_cad")
    assert total == pytest.approx(float(metrics["cfm_loss"] + metrics["nc_dfm_loss"] +
                                        .1 * (metrics["attn_sem_loss"] + metrics["attn_swap_loss"])))
    _, ordinary, ordinary_metrics = loss.objective(Model(), rng, None, actions, {}, mode, aligned=False)
    assert len(calls) == 1 and ordinary == ordinary_metrics["cfm_loss"] == 1
    assert all(ordinary_metrics[key] == 0 for key in ("nc_dfm_loss", "attn_sem_loss", "attn_swap_loss"))
