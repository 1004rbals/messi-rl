"""새 구조(attention actor + 의도별 연속값 + MAPPO critic) 전환 파이프라인. 사람 개입 없이 끝까지 진행한다.

1. (선택) 리그 루프의 지정 사이클 결정이 나올 때까지 기다렸다가 리그 루프와 그 학습을 멈춘다.
2. 현 champion을 교사로 증류 (rl.distill).
3. 증류된 학생 평가: 규칙 5 + champion (seed 24개).
4. PPO: 학생에서 시작, MAPPO critic 워밍업, 기준 정책 KL(학생), 상대 pool(최근 champion 3개 + 스냅샷), 종료 후 자동 평가.
5. 승격 규칙(champion 상대 ≥1.6, 규칙 평균 ≥2.7, 직전 champion 상대 ≥1.5) 적용 후 league/state.json 갱신,
   리그 루프를 새 구조(--central-critic)로 다시 시작. 승격이 안 돼도 다음 리그는 새 구조에서 이어 간다.
기록: league/log.jsonl
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from rl.league_loop import LEAGUE, ROOT, TACTICS, log, run, summarize, wait_gpu_free


def wait_cycle_decision(cycle):
    while True:
        for line in open(LEAGUE / "log.jsonl"):
            r = json.loads(line)
            if r.get("cycle") == cycle and r["msg"] in ("promoted", "no promotion", "training failed"):
                return r["msg"]
        time.sleep(60)


def stop_league():
    subprocess.run(["pkill", "-f", r"^[^ ]*python[^ ]* -m rl\.league_loop"])
    time.sleep(5)
    subprocess.run(["pkill", "-f", r"^[^ ]*python[^ ]* -m rl\.(ppo|eval_nn)"])
    time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-cycle", type=int, default=None)
    ap.add_argument("--distill-min", type=float, default=90)
    ap.add_argument("--ppo-hours", type=float, default=4)
    ap.add_argument("--league-cycles", type=int, default=10)
    ap.add_argument("--ppo-out", default=None, help="이 PPO 실행 폴더를 체크포인트에서 이어 간다")
    ap.add_argument("--batches", default="512,384,256", help="메모리 부족 시 차례로 줄일 경기 수")
    ap.add_argument("--student", default=None, help="이미 증류된 학생 체크포인트가 있으면 증류/평가를 건너뛴다")
    a = ap.parse_args()
    if a.wait_cycle is not None:
        log("arch_switch: waiting for league decision", cycle=a.wait_cycle)
        log("arch_switch: league decision", decision=wait_cycle_decision(a.wait_cycle))
        stop_league()
    st = json.load(open(LEAGUE / "state.json"))
    champ = st["champions"][-1]
    prev = st["champions"][-2] if len(st["champions"]) > 1 else None
    recent = [x["export"] for x in st["champions"][-3:]]
    stamp = datetime.now().strftime("%Y%m%d-%H%M")

    if a.student:
        student = a.student
    else:
        student = distill_and_eval(a, champ, recent, stamp)
        if student is None:
            return
    ppo_stage(a, st, champ, prev, recent, student)


def distill_and_eval(a, champ, recent, stamp):
    # 2. 증류
    dout = f"runs/{stamp}_distill_attn"
    log("arch_switch: distill start", teacher=champ["name"], out=dout)
    wait_gpu_free()
    rc = run([sys.executable, "-m", "rl.distill", "--teacher", champ["export"], "--out", dout,
              "--opp-ckpts", *recent, "--minutes", str(a.distill_min)], ROOT / f"{dout}.log")
    if rc != 0:
        log("arch_switch: distill failed", rc=rc); return None
    student = f"{dout}/ckpt.pkl"

    # 3. 증류 평가
    wait_gpu_free()
    ev = f"{dout}/eval.json"
    run([sys.executable, "-m", "rl.eval_nn", "--ckpt", student, "--modes", "det", "--opponents", *TACTICS,
         champ["export"], "--out", ev], ROOT / f"{dout}/eval.log")
    s = summarize(ROOT / ev, champ["export"], None)
    log("arch_switch: distilled student", **{k: v for k, v in s.items() if k != "summary"})
    return student


def ppo_stage(a, st, champ, prev, recent, student):

    # 4. PPO (새 구조 + MAPPO critic)
    pout = a.ppo_out or f"runs/{datetime.now().strftime('%Y%m%d-%H%M')}_ppo_attn_mappo"
    eval_opps = [champ["export"]] + ([prev["export"]] if prev else [])
    base = [sys.executable, "-m", "rl.ppo", "--out", pout, "--init", student, "--central-critic",
           "--critic-warmup", "40", "--bc-kl", "0", "--anchor-kl", "0.05", "--lr", "3e-5", "--minibatches", "64", "--epochs", "2",
           "--lr-decay-iters", str(int(a.ppo_hours * 500)), "--T", "64",
           "--minutes", str(a.ppo_hours * 60), "--opp-ckpts", *recent, "--ckpt-frac", "0.4",
           "--pool-slots", str(len(recent) + 3), "--snapshot-every-min", str(a.ppo_hours * 60 / 4),
           "--eval-every-min", "0", "--seed", "77"]
    from rl.league_loop import oom_at_start
    Path(ROOT / pout).mkdir(parents=True, exist_ok=True)
    batches = [int(x) for x in a.batches.split(",")]
    for n_try, batch in enumerate(batches):  # 메모리 부족이면(언제든) 경기 수를 줄여 체크포인트에서 이어 감
        resume = (ROOT / pout / "ckpt.pkl").exists()
        cmd = base + ["--batch", str(batch)] + (["--resume"] if resume else [])
        log("arch_switch: ppo start", out=pout, batch=batch, resume=resume)
        wait_gpu_free()
        (ROOT / pout / "cmd.txt").write_text(" ".join(cmd))
        rc = run(cmd, ROOT / pout / "stdout.log")
        text = open(ROOT / pout / "stdout.log", errors="ignore").read()
        if rc == 0 or "RESOURCE_EXHAUSTED" not in text:
            break
        (ROOT / pout / "stdout.log").rename(ROOT / pout / f"stdout_oom_{n_try}_b{batch}.log")
        if not resume and not (ROOT / pout / "ckpt.pkl").exists():
            for f in ("metrics.csv", "matches.csv"):
                (ROOT / pout / f).unlink(missing_ok=True)
        time.sleep(60)
    if rc != 0:
        log("arch_switch: ppo failed", rc=rc); return
    # 평가는 PPO 프로세스가 끝난 뒤 따로 (GPU를 비운 상태)
    wait_gpu_free()
    run([sys.executable, "-m", "rl.eval_nn", "--ckpt", f"{pout}/ckpt.pkl", "--modes", "det", "--opponents", *TACTICS,
         *eval_opps, "--out", f"{pout}/eval_final.json"], ROOT / pout / "eval_final.log")
    if not (ROOT / pout / "eval_final.json").exists():
        log("arch_switch: final eval failed"); return
    s = summarize(ROOT / pout / "eval_final.json", champ["export"], prev["export"] if prev else None)
    log("arch_switch: ppo candidate", **{k: v for k, v in s.items() if k != "summary"})

    # 5. 승격 판단과 리그 재시작
    ok = (s["vs_champ"] or 0) >= 1.6 and s["rule_avg"] >= 2.7 and (s["vs_prev"] is None or s["vs_prev"] >= 1.5)
    final = f"{pout}/ckpt.pkl"
    if ok:
        name = "attn_mappo_1"
        run([sys.executable, "-c", "import os; os.environ['JAX_PLATFORMS']='cpu'\n"
             "from rl.export import export; from footballworld import FootballWorld\n"
             f"export('{final}', 'champions/{name}/policy_export.pkl', FootballWorld())"])
        subprocess.run(["cp", str(ROOT / pout / "eval_final.json"), str(ROOT / "champions" / name / "eval.json")])
        st["champions"].append(dict(name=name, ckpt=final, export=f"champions/{name}/policy_export.pkl",
                                    stats={k: v for k, v in s.items() if k != "summary"}))
        log("promoted", champion=name, **{k: v for k, v in s.items() if k != "summary"})
        msg = f"새 구조(attention+MAPPO) {name} champion 승격 (champion 상대 {s['vs_champ']:.2f})"
    else:
        log("arch_switch: no promotion")
        msg = "새 구조(attention+MAPPO) PPO 4시간: champion 유지, 리그는 새 구조로 계속"
    st["start_ckpt"] = final
    st["ppo_extra"] = ["--central-critic", "--minibatches", "64", "--epochs", "2", "--batch", str(batch)]
    json.dump(st, open(LEAGUE / "state.json", "w"), indent=1)
    subprocess.run(["git", "add", "champions", "league"], cwd=ROOT)
    subprocess.run(["git", "commit", "-q", "-m", msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"],
                   cwd=ROOT)
    subprocess.run(["git", "push", "-q", "backup", "project"], cwd=ROOT)
    subprocess.Popen([sys.executable, "-m", "rl.league_loop", "--cycles", str(a.league_cycles), "--hours", "4"],
                     cwd=ROOT, stdout=open(LEAGUE / "loop.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    log("arch_switch: league restarted with new architecture")


if __name__ == "__main__":
    main()
