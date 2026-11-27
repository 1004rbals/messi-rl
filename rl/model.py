"""actor/critic MLP (순수 JAX, 파라미터는 dict).

actor: 선수 한 명의 특성 → 의도 logits(6, 가용 마스크 적용) + 연속값 평균(7).
       연속값 log-std는 상태와 무관한 학습 파라미터(7). 환경에 넣을 때 [-1, 1]로 clip.
critic: 같은 특성 → 가치 1개. (선수 관측이 전체 정보를 담고 있어 이를 중앙 상태 대신 쓴다.)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

N_INTENT = 6
N_CONT = 7
NEG = -1e9


def _dense(key, n_in, n_out, scale=1.0):
    w = jax.random.normal(key, (n_in, n_out)) * (scale / jnp.sqrt(n_in))
    return {"w": w.astype(jnp.float32), "b": jnp.zeros((n_out,), jnp.float32)}


def init_mlp(key, sizes, out_scale=0.01):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = [_dense(k, a, b, jnp.sqrt(2.0)) for k, a, b in zip(keys[:-1], sizes[:-2], sizes[1:-1])]
    layers.append(_dense(keys[-1], sizes[-2], sizes[-1], out_scale))
    return layers


def mlp(layers, x):
    for layer in layers[:-1]:
        x = jax.nn.gelu(x @ layer["w"] + layer["b"])
    return x @ layers[-1]["w"] + layers[-1]["b"]


def init_actor(key, n_feat, hidden=(256, 256), log_std=-1.0):
    return {"net": init_mlp(key, (n_feat, *hidden, N_INTENT + N_CONT)),
            "log_std": jnp.full((N_CONT,), log_std, jnp.float32)}


def init_critic(key, n_feat, hidden=(256, 256)):
    return {"net": init_mlp(key, (n_feat, *hidden, 1), out_scale=1.0)}


def actor_forward(params, feat, avail):
    out = mlp(params["net"], feat.astype(jnp.float32))
    logits = jnp.where(avail, out[..., :N_INTENT], NEG)
    mean = out[..., N_INTENT:]
    return logits, mean, params["log_std"]


def critic_forward(params, feat):
    return mlp(params["net"], feat.astype(jnp.float32))[..., 0]


def gauss_logp(x, mean, log_std):
    return jnp.sum(-0.5 * ((x - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), -1)


def sample_action(params, feat, avail, key, deterministic):
    """반환: intent, 연속 샘플(clip 전), logp(의도+연속)."""
    logits, mean, log_std = actor_forward(params, feat, avail)
    k1, k2 = jax.random.split(key)
    intent_s = jax.random.categorical(k1, logits)
    cont_s = mean + jnp.exp(log_std) * jax.random.normal(k2, mean.shape)
    intent = jnp.where(deterministic, jnp.argmax(logits, -1), intent_s)
    cont = jnp.where(deterministic, mean, cont_s)
    logp = jnp.take_along_axis(jax.nn.log_softmax(logits), intent[..., None], -1)[..., 0] + gauss_logp(cont, mean, log_std)
    return intent.astype(jnp.int32), cont, logp


def n_params(tree):
    return sum(x.size for x in jax.tree.leaves(tree))
