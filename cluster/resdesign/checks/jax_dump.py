"""Test 4, JAX side: build every design with the owner's JAX code (marin-pls experiments/references/depth_arch_qwen3.py
via per_layer_qwen3.PerLayerQwen3LMHeadModel) at a tiny f32 config, and save its weights (under the PyTorch port's
names), the tokens and the final hidden state (transformer(embed(tokens)) = final norm of the read-out state) to
checks/jax_ref/<case>.npz. Two weight sets per design: "init" (the JAX init) and "rand" (every norm weight and every
routing parameter randomised, so routing that is the identity at init is exercised).

Run on a vis node with marin-pls's venv and its own lib/ first on PYTHONPATH (marin-pls is read-only; nothing installed):
  cd /scratch/gpfs/KARTHIKN/wc9403/project/marin-pls && JAX_PLATFORMS=cpu \
  PYTHONPATH=$PWD:$PWD/lib/levanter/src:$PWD/lib/haliax/src nice -n 19 .venv/bin/python -B <this file>
"""
import os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax, jax.numpy as jnp, jax.random as jrandom, haliax as hax
from haliax import Axis, NamedArray
from levanter.layers.attention import AttentionBackend, AttentionMask
from levanter.layers.rotary import DefaultRotaryEmbeddingsConfig
from experiments.references.per_layer_qwen3 import PerLayerQwen3Config, PerLayerQwen3LMHeadModel

jax.config.update("jax_default_matmul_precision", "highest")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jax_ref")
os.makedirs(OUT, exist_ok=True)
L, D, HEADS, HD, I, V, T, B = 2, 64, 4, 16, 128, 256, 16, 2
tok = np.random.default_rng(0).integers(0, V, size=(B, T))
Batch, Pos = Axis("batch", B), Axis("position", T)
tokens = hax.named(jnp.asarray(tok, jnp.int32), (Batch, Pos))
CASES = [(a, {}) for a in ("preln", "lns", "deepnorm", "keel", "hc", "mhc", "attnres", "attnres_block")]
CASES.append(("attnres_block", {"attnres_blocks": 2}))   # 2 sublayers per block: exercises the running block sum


def build(arch, extra):
    cfg = PerLayerQwen3Config(max_seq_len=T, hidden_dim=D, intermediate_dim=I, num_layers=L, num_heads=HEADS,
                              num_kv_heads=HEADS, attn_backend=AttentionBackend.VANILLA, depth_arch=arch, scan_layers=False,
                              hybrid_norm=False, rope=DefaultRotaryEmbeddingsConfig(theta=500000.0), **extra)
    return cfg, PerLayerQwen3LMHeadModel.init(Axis("vocab", V), cfg, key=jrandom.PRNGKey(0))


def randomise(m, key):
    """Norm weights 1 + 0.3 N; routing parameters: hc offsets / projections and mhc phi / bias 0.3 N, gains and dynamic
    scales 0.05 + 0.3 U, attnres queries 0.3 N and key gains 1 + 0.3 N."""
    leaves = jax.tree_util.tree_leaves_with_path(m, is_leaf=lambda x: isinstance(x, NamedArray))
    for i, (p, a) in enumerate(leaves):
        if not isinstance(a, NamedArray):
            continue
        k = jax.tree_util.keystr(p)
        kk = jrandom.fold_in(key, i)
        n = jrandom.normal(kk, a.array.shape)
        if k.endswith(".scale") or k.endswith(".gain"):
            new = 0.05 + 0.3 * jrandom.uniform(kk, a.array.shape)
        elif ".hyper" in k or k.endswith("query"):
            new = 0.3 * n
        elif "key_gain" in k or "norm" in k or ".ln_" in k or ".post_" in k:
            new = 1.0 + 0.3 * n
        else:
            continue
        m = eqx_set(m, p, hax.named(new.astype(a.dtype), a.axes))
    return m


def eqx_set(tree, path, value):
    import equinox as eqx

    def get(t):
        for e in path:
            if isinstance(e, jax.tree_util.GetAttrKey):
                t = getattr(t, e.name)
            elif isinstance(e, jax.tree_util.SequenceKey):
                t = t[e.idx]
            else:
                raise TypeError(e)
        return t

    return eqx.tree_at(get, tree, value)


def arr(a, order):
    return np.asarray(a.rearrange(order).array, np.float32)


def torch_state(m, arch):
    st = m.transformer.layers.stacked
    sd = {"embed.weight": arr(m.embeddings.token_embeddings.weight, ("vocab", "embed")),
          "lm_head.weight": arr(m.lm_head.weight, ("vocab", "embed")),
          "norm": arr(m.transformer.norm.weight, ("embed",))}
    at, mlp = st.self_attn, st.mlp
    for i in range(L):
        pre = f"layers.{i}."
        sd[pre + "q_proj.weight"] = arr(at.q_proj.weight, ("layer", "kv_head", "q_heads_per_group", "head_size", "embed"))[i].reshape(HEADS * HD, D)
        sd[pre + "k_proj.weight"] = arr(at.k_proj.weight, ("layer", "kv_head", "head_size", "embed"))[i].reshape(HEADS * HD, D)
        sd[pre + "v_proj.weight"] = arr(at.v_proj.weight, ("layer", "kv_head", "head_size", "embed"))[i].reshape(HEADS * HD, D)
        sd[pre + "o_proj.weight"] = arr(at.o_proj.weight, ("layer", "embed", "heads", "head_size"))[i].reshape(D, HEADS * HD)
        sd[pre + "q_norm"] = arr(at.q_norm.weight, ("layer", "head_size"))[i]
        sd[pre + "k_norm"] = arr(at.k_norm.weight, ("layer", "head_size"))[i]
        sd[pre + "gate_proj.weight"] = arr(mlp.gate_proj.weight, ("layer", "mlp", "embed"))[i]
        sd[pre + "up_proj.weight"] = arr(mlp.up_proj.weight, ("layer", "mlp", "embed"))[i]
        sd[pre + "down_proj.weight"] = arr(mlp.down_proj.weight, ("layer", "embed", "mlp"))[i]
        if arch != "deepnorm":   # deepnorm's ln_1 / ln_2 exist in JAX but are never read
            sd[pre + "input_layernorm"] = arr(st.ln_1.weight, ("layer", "embed"))[i]
            sd[pre + "post_attention_layernorm"] = arr(st.ln_2.weight, ("layer", "embed"))[i]
        if arch in ("deepnorm", "keel"):
            if not (arch == "keel" and i == 0):   # keel's layer-0 post_1 is never read
                sd[pre + "post_1"] = arr(st.post_1.weight, ("layer", "embed"))[i]
            sd[pre + "post_2"] = arr(st.post_2.weight, ("layer", "embed"))[i]
        if arch == "hc":
            for j in range(2):
                hp = st.hyper[j]
                for name, order in (("read", ("layer", "stream")), ("res", ("layer", "stream", "stream_out")),
                                    ("write", ("layer", "stream_out")), ("w_read", ("layer", "embed")),
                                    ("w_res", ("layer", "embed", "stream_out")), ("w_write", ("layer", "embed")),
                                    ("scale", ("layer", "hp_scale"))):
                    sd[pre + f"hyper.{j}.{name}"] = arr(getattr(hp, name), order)[i]
        if arch == "mhc":
            for j in range(2):
                hp = st.hyper[j]
                sd[pre + f"hyper.{j}.phi"] = arr(hp.phi, ("layer", "stream", "embed", "mhc"))[i]
                sd[pre + f"hyper.{j}.bias"] = arr(hp.bias, ("layer", "mhc"))[i]
                sd[pre + f"hyper.{j}.gain"] = arr(hp.gain, ("layer", "hp_scale"))[i]
        if arch.startswith("attnres"):
            sd[pre + "query"] = arr(st.query, ("layer", "sub", "embed"))[i]
            sd[pre + "key_gain"] = arr(st.key_gain, ("layer", "sub", "embed"))[i]
    if arch.startswith("attnres"):
        sd["final_query"] = arr(m.transformer.final_query, ("embed",))
        sd["final_key_gain"] = arr(m.transformer.final_key_gain, ("embed",))
    return sd


fwd = jax.jit(lambda m: m.transformer(m.embeddings.embed(tokens), AttentionMask.causal()))
for arch, extra in CASES:
    cfg, m0 = build(arch, extra)
    tag = arch + "".join(f"_{k}{v}" for k, v in extra.items())
    for mode in ("init", "rand"):
        m = m0 if mode == "init" else randomise(m0, jrandom.PRNGKey(11))
        h = np.asarray(fwd(m).rearrange((Batch, Pos, cfg.Embed)).array, np.float32).reshape(B * T, D)
        sd = torch_state(m, arch)
        np.savez(os.path.join(OUT, f"{tag}_{mode}.npz"), tokens=tok, hidden=h, extra=str(extra),
                 **{"w:" + k: v for k, v in sd.items()})
        print(tag, mode, "hidden rms", float(np.sqrt((h ** 2).mean())), "params saved", len(sd), flush=True)
# init facts of the JAX code, for the PyTorch init check (same draws before the design's scaling: preln vs deepnorm/hc/mhc)
_, pre = build("preln", {})
facts = {}
for arch in ("deepnorm", "hc", "mhc"):
    _, m = build(arch, {})
    a, b = pre.transformer.layers.stacked, m.transformer.layers.stacked
    for nm, get in (("q", lambda s: s.self_attn.q_proj.weight), ("v", lambda s: s.self_attn.v_proj.weight),
                    ("o", lambda s: s.self_attn.o_proj.weight), ("gate", lambda s: s.mlp.gate_proj.weight),
                    ("up", lambda s: s.mlp.up_proj.weight), ("down", lambda s: s.mlp.down_proj.weight)):
        r = np.asarray(get(b).array) / np.asarray(get(a).array)
        facts[f"{arch}:{nm}"] = (float(r.min()), float(r.max()))
    if arch == "hc":
        hp = b.hyper[0]
        facts["hc:new"] = {f: float(np.abs(np.asarray(getattr(hp, f).array)).max()) for f in ("read", "res", "write", "w_read", "w_res", "w_write")}
        facts["hc:scale"] = np.asarray(hp.scale.array).ravel().tolist()
    if arch == "mhc":
        hp = b.hyper[0]
        facts["mhc:phi,bias max"] = (float(np.abs(np.asarray(hp.phi.array)).max()), float(np.abs(np.asarray(hp.bias.array)).max()))
        facts["mhc:gain"] = np.asarray(hp.gain.array).ravel().tolist()
_, m = build("attnres", {})
facts["attnres:query,key_gain,final_query,final_key_gain"] = [float(np.asarray(x.array).min()) for x in (
    m.transformer.layers.stacked.query, m.transformer.layers.stacked.key_gain, m.transformer.final_query, m.transformer.final_key_gain)] + [
    float(np.asarray(x.array).max()) for x in (m.transformer.layers.stacked.query, m.transformer.layers.stacked.key_gain,
                                                 m.transformer.final_query, m.transformer.final_key_gain)]
for k, v in facts.items():
    print("FACT", k, v)
