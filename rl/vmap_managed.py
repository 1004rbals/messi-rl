"""managed batch runner를 lax.map 대신 jax.vmap으로 배치하는 런타임 패치.

src/footballworld 파일은 수정하지 않는다. make_managed_batch_runner가 쓰는
batch_rollout(lax.map, 경기별 순차 실행)과 _map_shared를 vmap으로 바꿔 끼운다.
Step 0 측정에서 감독 없는 경로는 vmap이 B에 거의 선형으로 빨라졌다.
"""
from __future__ import annotations

import jax

import footballworld.managed_batch as _mb


def _vmap_batch(one):
    return jax.vmap(one)


def _vmap_shared(one_match):
    return jax.vmap(one_match, in_axes=(0, None))


def make_vmap_managed_batch_runner(*args, **kwargs):
    orig_b, orig_s = _mb.batch_rollout, _mb._map_shared
    _mb.batch_rollout, _mb._map_shared = _vmap_batch, _vmap_shared
    try:
        return _mb.make_managed_batch_runner(*args, **kwargs)
    finally:
        _mb.batch_rollout, _mb._map_shared = orig_b, orig_s
