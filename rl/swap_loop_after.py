"""일회용: 리그 사이클 N의 'next start' 기록 직후 루프를 새 코드로 재시작하고 출발점을 최고 후보로 고친다."""
import json, os, signal, subprocess, sys, time
from pathlib import Path
N = int(sys.argv[1]); ROOT = Path(__file__).resolve().parents[1]; L = ROOT / "league"
def ev():
    return [json.loads(l) for l in open(L / "log.jsonl") if l.strip()]
while not any(e.get("msg") == "cycle start" and e.get("cycle") == N + 1 for e in ev()):
    time.sleep(30)
time.sleep(20)
pids = subprocess.run(["pgrep", "-f", r"^[^ ]*python[^ ]* -m rl\.(league_loop|ppo)"], capture_output=True, text=True).stdout.split()
for p in pids:
    os.kill(int(p), signal.SIGTERM)
time.sleep(60)
st = json.load(open(L / "state.json"))
es = ev()
if not any(e.get("msg") == "promoted" and e.get("cycle") == N for e in es):
    cands = [e for e in es if e.get("msg") == "candidate" and e.get("cycle") == N]
    top = max(cands, key=lambda e: e.get("vs_champ") or 0, default=None)
    st["start_ckpt"] = top["ckpt"] if top and (top["vs_champ"] or 0) >= 1.5 else st["champions"][-1]["ckpt"]
json.dump(st, open(L / "state.json", "w"), indent=1)
with open(L / "log.jsonl", "a") as f:
    f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "msg": "loop restarted (next-start fix)", "cycle": N,
                        "start": st["start_ckpt"]}, ensure_ascii=False) + "\n")
subprocess.Popen([sys.executable, "-m", "rl.league_loop", "--cycles", "20", "--hours", "4"], cwd=ROOT,
                 stdout=open(L / "loop.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
