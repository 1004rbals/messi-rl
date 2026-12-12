"""자동 리그 루프: 학습 → 평가 → champion 선정 → 다음 학습을 사람 개입 없이 반복한다.

사이클마다
1. 현재 출발점(state.start_ckpt)에서 PPO를 --hours 동안 학습 (기준 정책 KL = champion, 상대 pool = 최근 champion들 + 스냅샷).
2. 후보 = 최종 체크포인트 + 학습 중간쯤 스냅샷. 둘을 동시에 평가(seed 24개, 규칙 5 + 최근 champion 최대 2개).
3. 승격 규칙 (모두 만족해야 함, 평가 오차를 고려한 보수적 기준):
   - 현 champion과 직접 대결 승점 >= 1.6 (평균 1.5가 동률)
   - 규칙 전술 평균 승점 >= 2.7
   - 직전 champion(있으면) 상대 승점 >= 1.5
   여러 후보가 통과하면 champion 상대 승점 + 규칙 평균이 큰 쪽.
4. 승격 시 champions/<이름>/에 export + 평가 JSON, git commit + `git push backup project`.
5. 다음 사이클은 승격 여부와 관계없이 이번 최종 체크포인트에서 이어 간다(기준 정책은 champion).
기록: league/state.json, league/log.jsonl. 중단 후 다시 실행하면 state에서 이어 간다.

사용: nohup python -m rl.league_loop --cycles 10 --hours 4 > league/loop.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAGUE = ROOT / "league"
TACTICS = ["salida_lavolpiana", "juego_de_posicion", "gegenpress", "catenaccio", "zona_mista"]
BC_INIT = "runs/20261128-1009_bc_v3_dagger/ckpt.pkl"


def log(msg, **kw):
    rec = dict(time=datetime.now().strftime("%Y-%m-%d %H:%M"), msg=msg, **kw)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    with open(LEAGUE / "log.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run(cmd, logfile=None):
    print("$", " ".join(cmd), flush=True)
    out = open(logfile, "w") if logfile else None
    return subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT if out else None).returncode


def gpu_used_mb():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def wait_gpu_free(timeout=900, max_used_mb=3000):
    """다른 rl 작업이 끝나고 GPU 메모리가 실제로 비워질 때까지 기다린다 (메모리 부족 방지)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = subprocess.run(["pgrep", "-f", "python -m rl.(ppo|eval_nn|bc)"], capture_output=True, text=True)
        if not r.stdout.strip() and gpu_used_mb() < max_used_mb:
            break
        time.sleep(20)
    time.sleep(30)


def oom_at_start(logfile):
    """학습이 시작 직후 GPU 메모리 부족으로 죽었는지 (metrics가 거의 없고 로그에 OOM)."""
    try:
        text = open(logfile, errors="ignore").read()
    except FileNotFoundError:
        return False
    return "RESOURCE_EXHAUSTED" in text and '"iteration": 20' not in text


def summarize(path, champ_export, prev_export):
    d = json.load(open(path))
    t = d["table"]
    rule = [t[f"det vs {x}"]["points_per_match"] for x in TACTICS]
    get = lambda p: (t.get(f"det vs {p}") or {}).get("points_per_match") if p else None
    return dict(rule_avg=sum(rule) / len(rule), rule_worst=min(rule), vs_champ=get(champ_export), vs_prev=get(prev_export),
                summary=d["summary"]["det"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--eval-only-out", default=None, help="첫 사이클: 이미 학습이 끝난 이 폴더로 거르기·평가부터 (중단 후 재개용)")
    a = ap.parse_args()
    LEAGUE.mkdir(exist_ok=True)
    st_path = LEAGUE / "state.json"
    st = json.load(open(st_path))
    for _ in range(a.cycles):
        c = st["cycle"] + 1
        champ = st["champions"][-1]
        prev = st["champions"][-2] if len(st["champions"]) > 1 else None
        recent_exports = [x["export"] for x in st["champions"][-3:]] + st.get("extra_opps", [])
        eval_opps = [champ["export"]] + ([prev["export"]] if prev else [])
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        out = f"runs/{stamp}_league_c{c:02d}"
        log("cycle start", cycle=c, champion=champ["name"], start=st["start_ckpt"], out=out)
        wait_gpu_free()
        import pickle as _pk
        has_critic = "critic" in _pk.load(open(ROOT / st["start_ckpt"], "rb"))
        init_args = (["--init", BC_INIT, "--init-ppo", st["start_ckpt"], "--critic-warmup", "0"] if has_critic
                     else ["--init", st["start_ckpt"], "--critic-warmup", "40"])  # 증류 직후: critic 새로 + 워밍업
        cmd = [sys.executable, "-m", "rl.ppo", "--out", out, *init_args, "--bc-kl", "0", "--anchor-kl", "0.05", "--lr", "3e-5",
               "--lr-decay-iters", str(int(a.hours * 560)), "--batch", "512", "--T", "64",
               "--minutes", str(a.hours * 60), "--opp-ckpts", *recent_exports, "--ckpt-frac", "0.4",
               "--pool-slots", str(len(recent_exports) + 3), "--snapshot-every-min", str(a.hours * 60 / 6),
               "--eval-every-min", "0", "--seed", str(100 + c)]
        cmd += st.get("ppo_extra", [])  # 예: ["--central-critic"] (새 구조 전환 후)
        # 기준 정책(anchor)은 champion: --init-ppo가 기준이 되므로, 출발점이 champion이 아니면 별도 처리
        if st["start_ckpt"] != champ["ckpt"]:
            cmd += ["--anchor-ppo", champ["ckpt"]]
        skip = bool(a.eval_only_out)
        if skip:  # 학습은 끝났고 평가만 남은 사이클
            out, a.eval_only_out = a.eval_only_out, None
            log("eval-only resume", cycle=c, out=out)
        Path(ROOT / out).mkdir(parents=True, exist_ok=True)
        if not skip:
            (ROOT / out / "cmd.txt").write_text(" ".join(cmd))
        rc = 0 if skip else run(cmd, ROOT / out / "stdout.log")
        for retry in range(3):  # 메모리 부족이면(언제든) 같은 사이클을 체크포인트에서 이어 감, 2번째부터 경기 수 줄임
            text = open(ROOT / out / "stdout.log", errors="ignore").read()
            if rc == 0 or "RESOURCE_EXHAUSTED" not in text:
                break
            (ROOT / out / "stdout.log").rename(ROOT / out / f"stdout_oom{retry + 1}.log")
            resume = (ROOT / out / "ckpt.pkl").exists()
            if not resume:
                for f in ("metrics.csv", "matches.csv"):
                    (ROOT / out / f).unlink(missing_ok=True)
            idx = [i for i, x in enumerate(cmd) if x == "--batch"]  # 마지막 --batch가 실제 값 (argparse 규칙)
            b = cmd[idx[-1] + 1] if idx else "512"
            if retry >= 1:
                b = str(max(256, int(b) - 128))
            cmd = [x for x in cmd if x != "--resume"] + ["--batch", b] + (["--resume"] if resume else [])
            log("OOM, retrying", cycle=c, retry=retry + 1, batch=b, resume=resume)
            time.sleep(120)
            wait_gpu_free()
            rc = run(cmd, ROOT / out / "stdout.log")
        if rc != 0:
            log("training failed", cycle=c, rc=rc)
            # NaN 등으로 실패: 다음 사이클은 champion에서 다시 (seed는 바뀜)
            st["start_ckpt"] = champ["ckpt"]; st["cycle"] = c
            json.dump(st, open(st_path, "w"), indent=1)
            continue
        final = f"{out}/ckpt.pkl"
        snaps = sorted((ROOT / out).glob("snap_*.pkl"))
        # 후보 거르기(12/08 사용자 선택): 스냅샷 전부 + 최종을 champion과 한 번의 평가로 붙여 본다.
        # champion을 주인공(--ckpt)으로, 후보들을 상대(--opponents)로 두면 한 배치(후보당 48경기)로 끝난다.
        pool_c = [("final", final)] + [(p.stem, str(p.relative_to(ROOT))) for p in snaps]
        scr = f"{out}/screen.json"
        wait_gpu_free()
        run([sys.executable, "-m", "rl.eval_nn", "--ckpt", champ["export"], "--modes", "det",
             "--opponents", *[ck for _, ck in pool_c], "--out", scr], ROOT / f"{out}/screen.log")
        scored = []
        if (ROOT / scr).exists():
            t = json.load(open(ROOT / scr))["table"]
            for name, ck in pool_c:
                r = t.get(f"det vs {ck}")
                if r:
                    pts = 3 * r["loss"] + r["draw"]  # 후보 관점 승점 = champion의 패*3 + 무
                    scored.append((pts, name, ck))
            log("screen", cycle=c, scores={n: round(p, 2) for p, n, _ in scored})
        scored.sort(reverse=True)
        cands = [(n, ck) for _, n, ck in scored[:2]] or [("final", final)]
        results = []
        for name, ck in cands:  # 하나씩 (동시 평가 중 잘못된 결과가 나온 적이 있음, 12/05)
            ev = f"{out}/eval_cand_{name}.json"
            for attempt in range(2):
                wait_gpu_free()
                run([sys.executable, "-m", "rl.eval_nn", "--ckpt", ck, "--modes", "det", "--opponents", *TACTICS,
                     *eval_opps, "--out", ev], ROOT / f"{out}/eval_cand_{name}.log")
                if not (ROOT / ev).exists():
                    break
                s = summarize(ROOT / ev, champ["export"], prev["export"] if prev else None)
                if s["rule_avg"] >= 1.5 or attempt == 1:  # 규칙 평균이 비정상적으로 낮으면 한 번 다시 평가
                    break
                log("suspicious eval, re-running", cycle=c, name=name, rule_avg=s["rule_avg"])
            if (ROOT / ev).exists():
                results.append((name, ck, ev, s))
                log("candidate", cycle=c, name=name, ckpt=ck, **{k: v for k, v in s.items() if k != "summary"})
        ok = [r for r in results if (r[3]["vs_champ"] or 0) >= 1.6 and r[3]["rule_avg"] >= 2.7
              and (r[3]["vs_prev"] is None or r[3]["vs_prev"] >= 1.5)]
        if ok:
            best = max(ok, key=lambda r: r[3]["vs_champ"] + r[3]["rule_avg"])
            name = f"league_c{c:02d}_{best[0]}"
            dst = ROOT / "champions" / name
            dst.mkdir(parents=True, exist_ok=True)
            run([sys.executable, "-c",
                 "import os; os.environ['JAX_PLATFORMS']='cpu'\n"
                 "from rl.export import export; from footballworld import FootballWorld\n"
                 f"export('{best[1]}', 'champions/{name}/policy_export.pkl', FootballWorld())"])
            subprocess.run(["cp", str(ROOT / best[2]), str(dst / "eval.json")])
            st["champions"].append(dict(name=name, ckpt=best[1], export=f"champions/{name}/policy_export.pkl",
                                        cycle=c, stats={k: v for k, v in best[3].items() if k != "summary"}))
            log("promoted", cycle=c, champion=name, **{k: v for k, v in best[3].items() if k != "summary"})
            msg = (f"리그 사이클 {c}: {name} champion 승격 (champion 상대 {best[3]['vs_champ']:.2f}, "
                   f"규칙 평균 {best[3]['rule_avg']:.2f})")
        else:
            log("no promotion", cycle=c)
            msg = f"리그 사이클 {c}: champion 유지 ({champ['name']})"
        # 다음 출발점: 승격되면 승격된 체크포인트, 아니면 가장 나은 후보가 champion 이상(≥1.5)일 때만 최종에서 이어 가고
        # champion보다 약하면 champion에서 다시 (12/08: 최종 체크포인트가 중간보다 약한 경우가 반복됨)
        if ok:
            st["start_ckpt"] = best[1]
        else:
            # 12/11: 최종이 아니라 가장 나은 후보에서 이어 간다 (c18: 최고 snap 1.52인데 최종 0.92에서 이어 간 문제)
            top = max(results, key=lambda r: r[3]["vs_champ"] or 0, default=None)
            st["start_ckpt"] = top[1] if top and (top[3]["vs_champ"] or 0) >= 1.5 else champ["ckpt"]
        log("next start", cycle=c, start=st["start_ckpt"])
        st["cycle"] = c
        json.dump(st, open(st_path, "w"), indent=1)
        subprocess.run(["git", "add", "champions", "league"], cwd=ROOT)
        subprocess.run(["git", "commit", "-q", "-m", msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"],
                       cwd=ROOT)
        for attempt in range(4):
            if subprocess.run(["git", "push", "-q", "backup", "project"], cwd=ROOT).returncode == 0:
                break
            time.sleep(10 * 2 ** attempt)


if __name__ == "__main__":
    main()
