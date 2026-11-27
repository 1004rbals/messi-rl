"""오프닝(로스터 샘플링 + 오프닝 감독 + reset) pool 생성/로드.

오프닝 생성은 경기당 수 초가 걸리고 호스트 메모리가 누수되므로(Step 0),
CPU 백엔드 작업 프로세스에서 미리 만들어 data/pools/<이름>/ 에 저장한다.
파일 하나 = (seed, team0 전술, team1 전술) 하나.

사용: python -m rl.pool --name eval24 --seeds 0-23 --all-pairs --workers 4
"""
from __future__ import annotations

import argparse
import itertools
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "data" / "pools"
PER_PROCESS = 20  # 누수 때문에 프로세스 하나당 이 개수까지만 만든다


class Opening(NamedTuple):
    seed: int
    plans: tuple[str, str]
    rollout: object
    setup: object
    squad: object
    management: object
    roster: object


def path_for(name: str, seed: int, plans) -> Path:
    return POOL_DIR / name / f"s{seed:06d}_{plans[0]}__{plans[1]}.pkl"


def _worker(name: str, jobs: list[tuple[int, str, str]]) -> None:
    import jax
    from footballworld import FootballWorld
    from rl.match_setup import opening

    env = FootballWorld()
    for seed, p0, p1 in jobs:
        out = path_for(name, seed, (p0, p1))
        if out.exists():
            continue
        created, roster, _ = opening(env, seed, (p0, p1))
        from rl.pool import Opening as _Opening  # __main__이 아닌 모듈 경로로 저장
        item = _Opening(seed, (p0, p1), *jax.device_get((
            created.reset.rollout, created.reset.setup, created.management.squad,
            created.management.state, roster)))
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(item, f)
        os.replace(tmp, out)


def generate(name: str, jobs: list[tuple[int, str, str]], workers: int) -> None:
    (POOL_DIR / name).mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not path_for(name, j[0], j[1:]).exists()]
    print(f"pool {name}: {len(jobs)} total, {len(todo)} to build", flush=True)
    batches = [todo[i:i + PER_PROCESS] for i in range(0, len(todo), PER_PROCESS)]
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    running: list[subprocess.Popen] = []
    t0 = time.time()
    while batches or running:
        while batches and len(running) < workers:
            b = batches.pop(0)
            arg = ";".join(f"{s},{a},{c}" for s, a, c in b)
            running.append(subprocess.Popen(
                [sys.executable, "-m", "rl.pool", "--name", name, "--_jobs", arg],
                cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
        for p in list(running):
            if p.poll() is not None:
                running.remove(p)
                if p.returncode != 0:
                    raise RuntimeError(p.stderr.read().decode()[-2000:])
        done = len(jobs) - sum(not path_for(name, j[0], j[1:]).exists() for j in jobs)
        print(f"  {done}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(10)


class _Unpickler(pickle.Unpickler):
    # 워커가 `python -m rl.pool`로 돌면 클래스가 __main__.Opening으로 저장된다
    def find_class(self, module, name):
        if name == "Opening":
            return Opening
        return super().find_class(module, name)


def load(name: str, seed: int, plans) -> Opening:
    with open(path_for(name, seed, plans), "rb") as f:
        return _Unpickler(f).load()


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    from rl.match_setup import TACTICS

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", default="0-23")
    ap.add_argument("--all-pairs", action="store_true", help="5x5 전술 순서쌍 전부")
    ap.add_argument("--plans", nargs=2, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--_jobs", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._jobs:
        jobs = [(int(s), p0, p1) for s, p0, p1 in (x.split(",") for x in a._jobs.split(";"))]
        _worker(a.name, jobs)
        return
    pairs = list(itertools.product(TACTICS, TACTICS)) if a.all_pairs else [tuple(a.plans)]
    jobs = [(s, p0, p1) for s in parse_seeds(a.seeds) for p0, p1 in pairs]
    generate(a.name, jobs, a.workers)


if __name__ == "__main__":
    main()
