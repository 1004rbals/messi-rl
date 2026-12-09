"""제출 크기(계산량 2,000만 flops 이하) 모델 트랙 시작: 증류 완료 대기 → 평가 → export·제출 검사 → 리그 시작.

큰 모델 리그 상태는 league/state_big_model.json에 보관하고, league/state.json을 작은 모델 트랙으로 새로 쓴다.
큰 champion들(c14, c11)은 champion이 아닌 고정 연습 상대(extra_opps)로 상대 pool에 남긴다.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from rl.league_loop import LEAGUE, ROOT, TACTICS, log, run, summarize, wait_gpu_free

BIG = ["champions/league_c14_snap_00467/policy_export.pkl", "champions/league_c11_mid/policy_export.pkl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distill-dir", required=True)
    ap.add_argument("--name", default="small48_distill")
    ap.add_argument("--cycles", type=int, default=30)
    a = ap.parse_args()
    d = ROOT / a.distill_dir
    logf = Path(str(d) + ".log")
    while not any(l.startswith("done") for l in logf.read_text(errors="ignore").splitlines()):
        time.sleep(60)
    ck = f"{a.distill_dir}/ckpt.pkl"
    log("small track: distill finished", ckpt=ck)
    exp = f"champions/{a.name}/policy_export.pkl"
    (ROOT / "champions" / a.name).mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-c", "import os; os.environ['JAX_PLATFORMS']='cpu'\n"
         "from rl.export import export; from footballworld import FootballWorld\n"
         f"export('{ck}', '{exp}', FootballWorld())"])
    # 제출 검사(계산량 등)
    subprocess.run(f"JAX_PLATFORMS=cpu {sys.executable} -m rl.submission --ckpt {exp} --dry-run "
                   f"> {ROOT / 'champions' / a.name / 'submission_check.txt'} 2>&1", shell=True, cwd=ROOT)
    chk = (ROOT / "champions" / a.name / "submission_check.txt").read_text().splitlines()
    log("small track: submission check", result=[l for l in chk if l.startswith(("OK", "REJECTED"))])
    wait_gpu_free()
    ev = f"{a.distill_dir}/eval.json"
    run([sys.executable, "-m", "rl.eval_nn", "--ckpt", ck, "--modes", "det", "--opponents", *TACTICS, *BIG,
         "--out", ev], ROOT / f"{a.distill_dir}/eval.log")
    if (ROOT / ev).exists():
        s = summarize(ROOT / ev, BIG[0], BIG[1])
        log("small track: distilled student", **{k: v for k, v in s.items() if k != "summary"})
        subprocess.run(["cp", str(ROOT / ev), str(ROOT / "champions" / a.name / "eval.json")])
    st = dict(cycle=14, start_ckpt=ck, champions=[dict(name=a.name, ckpt=ck, export=exp)], extra_opps=BIG,
              ppo_extra=["--central-critic", "--minibatches", "32", "--epochs", "2", "--batch", "384"],
              note="small model track (submission budget). big-model league state: league/state_big_model.json")
    json.dump(st, open(LEAGUE / "state.json", "w"), indent=1)
    subprocess.run(["git", "add", "champions", "league"], cwd=ROOT)
    subprocess.run(["git", "commit", "-q", "-m", f"제출 크기 모델 트랙 시작: {a.name} 증류 완료\n\n"
                    "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], cwd=ROOT)
    subprocess.run(["git", "push", "-q", "backup", "project"], cwd=ROOT)
    subprocess.Popen([sys.executable, "-m", "rl.league_loop", "--cycles", str(a.cycles), "--hours", "4"],
                     cwd=ROOT, stdout=open(LEAGUE / "loop.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    log("small track: league started")


if __name__ == "__main__":
    main()
