"""Opt-in SmolVLA QDFM adaptation, pinned to LeRobot 0.3.3. No inference hooks."""

from contextlib import ExitStack

import numpy as np

from openpi.training import bpx_counterfactual as cf
from smolvla_bpx.dataset import ACTION, CAMERAS, HORIZON


METHODS = ("baseline", "matched_cfm", "qdfm")
NC_WEIGHT = 1.0
ATTENTION_WEIGHT = 0.1


def reviewed_quads(release):
    manifest = release.split_path.with_name("quadruples.json")
    if release.split.get("sampling_protocol") != cf.REPLAY_PROTOCOL:
        raise ValueError("SmolVLA paired recipes require the reviewed replay15_v003 grouped split")
    quads, _ = cf.bound_quads(manifest, release.root, release.split_path, require_attention=True)
    print(f"Verified {len(quads)} train quadruples; manifest: {manifest}", flush=True)
    return quads


def recipe_metadata(release, method):
    return {
        "method": method, "sampler_version": "bpx_replay15_multiquad_v1",
        "sampling": cf.REPLAY_PROTOCOL, "quad_sha256": release.split["quad_manifest_sha256"],
        "trainable_extension": "last_two_text_layers_qk",
        "shared_time_noise": method == "qdfm",
        "lambda_nc": NC_WEIGHT if method == "qdfm" else 0.,
        "lambda_attention": ATTENTION_WEIGHT if method == "qdfm" else 0.,
        "attention_probe": "last_two_text_layers_to_left_eye_v1" if method == "qdfm" else None,
    }


class QuadBatches:
    """Pack G independent quads per aligned update, preserving the 3:1 update schedule."""

    def __init__(self, release, quads, batch_size, seed, completed, steps, *, smoke=False):
        if batch_size < 4 or batch_size % 4:
            raise ValueError("Paired SmolVLA recipes require a multiple of 4 samples")
        self.groups = batch_size // 4
        self.completed, self.steps = completed, steps
        self.sampler = cf.QuadBatchSampler(
            quads, release.episodes, sorted(release.split["train_episodes"]), seed,
            old_replay_episodes=release.split["old_replay_episodes"],
        )
        self.smoke = smoke

    def __iter__(self):
        # A virtual block of G original 4-update cycles contains 3G ordinary
        # groups and G aligned groups. Pack them without mixing update types.
        first = self.completed // 4 * 4
        self.sampler.start_step = first * self.groups
        stream = iter(self.sampler)
        for block in range(first, self.steps, 4):
            ordinary, aligned = [], []
            for _ in range(self.groups):
                for _ in range(3):
                    ordinary.extend(next(stream))
                aligned.extend(next(stream))
            if self.smoke:
                # Exercise both reviewed loss terms, even when some groups have no swap edge.
                aligned = []
                for i in range(self.groups):
                    edge = 2 * (i % 2)
                    q = next(q for q in self.sampler.quads if any(q.attention[edge:edge + 2]))
                    aligned.extend((self.sampler.offsets[ep] + lo, q.attention)
                                   for ep, (lo, _) in zip(q.episodes, q.windows, strict=True))
            size = 4 * self.groups
            for slot in range(4):
                if self.completed <= block + slot < self.steps:
                    yield aligned if slot == 3 else ordinary[slot * size:(slot + 1) * size]


class IndexedWindows:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        index, edges = key
        sample = self.data[index]
        if edges is not None:
            sample = {**sample, "attention_edges": np.asarray(edges, dtype=bool)}
        return sample


def projections(policy):
    backbone = policy.model.vlm_with_expert.get_vlm_model()
    layers = backbone.text_model.layers
    if len(layers) < 2:
        raise ValueError("Expected at least two SmolVLM text layers")
    return [(layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.head_dim) for layer in layers[-2:]]


def enable_text_qk(policy):
    # The public base freezes the VLM, so a text-to-image attention penalty
    # alone would otherwise have no path to any trainable parameter.
    if not policy.config.train_expert_only or not policy.config.freeze_vision_encoder:
        raise ValueError("Unexpected base freezing policy; paired recipes require the pinned SmolVLA base")
    for q, k, _ in projections(policy):
        q.requires_grad_(True)
        k.requires_grad_(True)


def difference_loss(velocity, actions, times):
    # SmolVLA as well as pi0.5 uses u_t = noise - action. Never compare
    # different quadruples, even when they share the same optimizer update.
    residual = (velocity[..., :18].float() + actions[..., :18].float()).reshape(-1, 4, HORIZON, 18)

    def mean_edges(edges):
        return sum((residual[:, i] - residual[:, j]).square().mean(dim=(1, 2)) for i, j in edges) / len(edges)

    return (times * (mean_edges(cf.SEMANTIC_EDGES) + mean_edges(cf.SPATIAL_EDGES))).mean()


def attention_loss(maps, edges):
    import torch

    mass = maps.float().reshape(-1, 4, maps.shape[-1]) + 1e-8
    p = mass / mass.sum(-1, keepdim=True)
    unit = torch.nn.functional.normalize(p, dim=-1)
    logp = p.log()
    sem = torch.stack([(unit[:, i] * unit[:, j]).sum(-1) for i, j in cf.SEMANTIC_EDGES], dim=1)
    swap = torch.stack([.5 * ((p[:, i] - p[:, j]) * (logp[:, i] - logp[:, j])).sum(-1)
                        for i, j in cf.SWAP_EDGES], dim=1)

    def masked(values, active):
        # Preserve pi0.5's masked mean per quadruple, including zero if no edge is enabled.
        return ((values * active).sum(1) / active.sum(1).clamp_min(1)).mean()

    return masked(sem, edges[:, :2]), masked(swap, edges[:, 2:])


def text_to_eye(q, k, head_dim, image_lengths, specials, lang_mask, task_mask, rope):
    """Reconstruct only the language rows of the native masked GQA softmax."""
    import torch

    if len(image_lengths) != len(CAMERAS) or min(image_lengths) <= 0:
        raise ValueError("Expected left eye and two wrist image embeddings")
    # Native embed_prefix packs [start x2, patches, end] per camera when enabled.
    first = 2 if specials else 0
    text_start = sum(image_lengths) + (3 * len(image_lengths) if specials else 0)
    text_end = text_start + lang_mask.shape[1]
    if q.shape[1] < text_end + 1 or q.shape[1] != k.shape[1]:
        raise ValueError("Unexpected SmolVLA prefix length")
    # All image keys are present. State/action tokens occupy subsequent
    # attention blocks and cannot be read by the language queries.
    key_mask = torch.nn.functional.pad(lang_mask.bool(), (text_start, 0), value=True)
    positions = key_mask.long().cumsum(1) - 1
    batch = q.shape[0]
    query = rope(q[:, text_start:text_end].reshape(batch, lang_mask.shape[1], -1, head_dim),
                 positions[:, text_start:]).float()
    keys = rope(k[:, :text_end].reshape(batch, text_end, -1, head_dim), positions).float()
    if query.shape[2] % keys.shape[2]:
        raise ValueError("Incompatible SmolVLA attention heads")
    # Group queries by KV head, rather than materializing repeated K/V tensors.
    grouped = query.reshape(batch, lang_mask.shape[1], keys.shape[2], -1, head_dim)
    logits = torch.einsum("bqhgd,bkhd->bhgqk", grouped, keys) * (head_dim ** -.5)
    probs = logits.masked_fill(~key_mask[:, None, None, None, :], torch.finfo(logits.dtype).min).softmax(-1)
    eye = probs[..., first:first + image_lengths[0]]
    return torch.einsum("bhgqp,bq->bp", eye, task_mask.float())


def paired_forward(policy, batch, actions, noise, time):
    from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
    import torch

    model = policy.model
    images, image_masks = policy.prepare_images(batch)
    if len(images) != 3 or not all(bool(mask.all()) for mask in image_masks):
        raise ValueError("QDFM requires all three BPX views")
    tokens, lang_mask = policy.prepare_language(batch)
    excluded = list(policy.language_tokenizer.all_special_ids)
    newline = policy.language_tokenizer.encode("\n", add_special_tokens=False)
    if len(newline) == 1:
        excluded.extend(newline)
    task_mask = lang_mask & ~torch.isin(tokens, tokens.new_tensor(excluded))
    if not bool(task_mask.any(dim=1).all()):
        raise ValueError("QDFM requires at least one valid instruction token per sample")
    lengths, velocity, maps = [], [], []
    backbone = model.vlm_with_expert.get_vlm_model()
    with ExitStack() as stack:
        def observe(module, callback):
            stack.callback(module.register_forward_hook(lambda _m, _args, output: callback(output)).remove)

        observe(backbone.connector, lambda output: lengths.append(output.shape[1]))
        observe(model.action_out_proj, velocity.append)
        for q, k, dim in projections(policy):
            # Both projections run exactly once per prefix layer in 0.3.3.
            captured = []
            observe(q, captured.append)

            def capture_key(key, queries=captured, head_dim=dim):
                query, = queries
                maps.append(text_to_eye(query, key, head_dim, lengths, model.add_image_special_tokens,
                                        lang_mask, task_mask, apply_rope))

            observe(k, capture_key)
        losses = model.forward(images, image_masks, tokens, lang_mask, policy.prepare_state(batch),
                               actions, noise=noise, time=time)
    if len(velocity) != 1 or len(maps) != 2 or not all(m.requires_grad for m in maps):
        raise RuntimeError("Missing differentiable SmolVLA velocity / last-two-layer attention probe")
    return losses.mean(), velocity[0], torch.stack(maps).mean(0)


def objective(policy, batch, edges, *, verify=False):
    import torch

    size = len(batch[ACTION])
    if size % 4 or edges.shape != (size, 4) or edges.dtype != torch.bool:
        raise ValueError("Incomplete QDFM group or attention mask")
    masks = edges.reshape(-1, 4, 4)
    if not torch.equal(masks, masks[:, :1].expand_as(masks)) or bool(batch["actions_id_pad"].any()):
        raise ValueError("Each aligned quadruple must share reviewed edges and contain no padded action")
    for start in range(0, size, 4):
        a, b, c, d = batch["task"][start:start + 4]
        if not (a == c and b == d and a != b):
            raise ValueError("QDFM prompts disagree with the reviewed role order")
    normalized = policy.normalize_targets(policy.normalize_inputs(batch))
    actions = policy.prepare_action(normalized)
    groups = size // 4
    times = policy.model.sample_time(groups, actions.device)
    noise = policy.model.sample_noise((groups, *actions.shape[1:]), actions.device)
    cfm, velocity, maps = paired_forward(policy, normalized, actions, noise.repeat_interleave(4, 0),
                                         times.repeat_interleave(4, 0))
    nc = difference_loss(velocity, actions, times)
    sem, swap = attention_loss(maps, masks[:, 0].to(actions.device))
    total = cfm + NC_WEIGHT * nc + ATTENTION_WEIGHT * (sem + swap)
    if verify:
        qk = [proj.weight for q, k, _ in projections(policy) for proj in (q, k)]
        for name, loss, params in (("NC-DFM", nc, [policy.model.action_out_proj.weight]),
                                   ("Attention semantic", sem, qk), ("Attention swap", swap, qk)):
            gradients = torch.autograd.grad(loss, params, retain_graph=True)
            norm = torch.stack([g.float().norm() for g in gradients]).norm()
            if not bool(torch.isfinite(norm)) or not bool(norm > 0):
                raise RuntimeError(f"{name} gradient is zero or non-finite; check the paired batch")
            print(f"[QDFM PREFLIGHT] {name} gradient norm={float(norm):.6g}", flush=True)
    return total, {"cfm_loss": float(cfm.detach()), "nc_dfm_loss": float(nc.detach()),
                   "attn_sem_loss": float(sem.detach()), "attn_swap_loss": float(swap.detach())}
