"""Print the JAX parameter tree (names, axes) of every design at the tiny config (helper for jax_dump.py)."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax, jax.random as jrandom, haliax as hax
from haliax import Axis, NamedArray
from levanter.layers.attention import AttentionBackend
from levanter.layers.rotary import DefaultRotaryEmbeddingsConfig
from experiments.references.per_layer_qwen3 import PerLayerQwen3Config, PerLayerQwen3LMHeadModel
for arch in ("deepnorm", "keel", "hc", "mhc", "attnres"):
    cfg = PerLayerQwen3Config(max_seq_len=16, hidden_dim=64, intermediate_dim=128, num_layers=2, num_heads=4, num_kv_heads=4,
                              attn_backend=AttentionBackend.VANILLA, depth_arch=arch, scan_layers=False, hybrid_norm=False,
                              rope=DefaultRotaryEmbeddingsConfig(theta=500000.0))
    m = PerLayerQwen3LMHeadModel.init(Axis("vocab", 256), cfg, key=jrandom.PRNGKey(0))
    print("==", arch, cfg.layer_norm_epsilon, type(m.embeddings).__name__)
    for p, a in jax.tree_util.tree_leaves_with_path(m, is_leaf=lambda x: isinstance(x, NamedArray)):
        if isinstance(a, NamedArray):
            print(jax.tree_util.keystr(p), [(ax.name, ax.size) for ax in a.axes], a.dtype)
