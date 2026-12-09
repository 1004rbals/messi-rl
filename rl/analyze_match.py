"""경기 기록(tracking.npz)에서 '정상 축구로 진행되는지' 판단할 지표를 뽑는다.

팀별: 점유율, 패스/슛 시도(접촉 의도 기준), 슛 거리, 골과 자책골, 재개 종류별 횟수, 경고,
골키퍼가 자기 골문에서 떨어진 평균 거리, 팀 대형(평균 위치, 앞뒤·좌우 퍼짐), 선수 평균 속도와 정지 비율,
경기장 밖 위치 비율, 선수 간 최소 거리(한 곳에 몰림 여부).
사용: python -m rl.analyze_match <렌더 출력 폴더>... (여러 개를 나란히 비교)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HALF_L, HALF_W = 52.5, 34.0
INTENT = {2: "PASS", 3: "SHOT"}
RK = {1: "kickoff", 2: "throwin", 3: "goalkick", 4: "corner", 5: "freekick", 6: "penalty", 7: "offside", 8: "gk_hold"}


def load(folder: Path):
    z = np.load(folder / "tracking.npz", allow_pickle=True)
    chunks = sorted(k for k in z.keys() if k.startswith("chunk-"))
    return np.concatenate([z[k] for k in chunks])


def analyze(folder: Path, our_team: int | None = None):
    d = load(folder)
    n = len(d)
    team = d["player_team"][0]
    out = {"frames": n, "minutes": round(n / 600, 1), "final_score": d["score"][-1].tolist()}
    live = d["ball_live"]
    poss = d["possession_team"]
    ctrl = live & (poss >= 0)
    for t in (0, 1):
        r = {}
        r["possession_pct"] = round(100 * float((poss[ctrl] == t).mean()), 1) if ctrl.any() else None
        # 공격 방향: attack_direction[t] (+1이면 +x 골대를 공격)
        dirn = d["attack_direction"][:, t]
        # 새로 생긴 접촉(마지막 접촉 actor/의도가 바뀐 프레임) 중 킥이 적용된 것
        actor = d["last_contact_actor"]; intent = d["last_contact_intent"]; kick = d["last_contact_kick_applied"]
        new = np.r_[False, (actor[1:] != actor[:-1]) | (intent[1:] != intent[:-1]) | (kick[1:] & ~kick[:-1])]
        mine = new & kick & (actor >= 0) & (team[np.clip(actor, 0, 21)] == t)
        r["passes"] = int((mine & (intent == 2)).sum())
        shots = mine & (intent == 3)
        r["shots"] = int(shots.sum())
        if shots.any():
            bx = d["ball_position"][shots, 0] * dirn[shots]
            r["shot_dist_median_m"] = round(float(np.median(np.hypot(HALF_L - bx, d["ball_position"][shots, 1]))), 1)
        # 골/자책골: 점수 변화 직전의 마지막 접촉 선수 팀
        sc = d["score"][:, t]
        gidx = np.flatnonzero(np.diff(sc) > 0) + 1
        own = 0
        for g in gidx:
            a = actor[g - 1]
            if a >= 0 and team[a] != t:
                own += 1
        r["goals"] = int(len(gidx)); r["goals_last_touch_by_opponent"] = own
        rk = d["restart_kind"]; rt = d["restart_team"]
        newr = np.r_[False, (rk[1:] != rk[:-1]) & (rk[1:] > 0)]
        r["restarts"] = {RK.get(int(k), str(k)): int((newr & (rk == k) & (rt == t)).sum()) for k in range(2, 9)}
        r["yellow_cards"] = int(d["player_yellow_cards"][-1][team == t].sum())
        r["sent_off_end"] = int(d["player_sent_off"][-1][team == t].sum())
        act = d["player_active"][:, team == t]
        pos = d["player_position"][:, team == t]; vel = d["player_velocity"][:, team == t]
        gk = d["player_goalkeeper"][:, team == t] & act
        own_goal_x = -HALF_L * dirn
        if gk.any():
            gpos = pos[gk]; gx = np.repeat(own_goal_x[:, None], gk.shape[1], 1)[gk]
            r["gk_dist_from_own_goal_m"] = round(float(np.hypot(gpos[:, 0] - gx, gpos[:, 1]).mean()), 1)
        ax = pos[..., 0] * dirn[:, None]  # 공격 방향 기준 x
        m = act & live[:, None]
        r["centroid_x_attack_frame_m"] = round(float(ax[m].mean()), 1)
        r["depth_spread_m"] = round(float(np.mean([ax[i][m[i]].std() for i in range(0, n, 50) if m[i].sum() > 2])), 1)
        r["width_spread_m"] = round(float(np.mean([pos[i, m[i], 1].std() for i in range(0, n, 50) if m[i].sum() > 2])), 1)
        sp = np.hypot(vel[..., 0], vel[..., 1])
        r["mean_speed_mps"] = round(float(sp[m].mean()), 2)
        r["idle_pct(<0.3m/s)"] = round(100 * float((sp[m] < 0.3).mean()), 1)
        r["out_of_pitch_pct"] = round(100 * float(((np.abs(pos[..., 0]) > HALF_L + 1) | (np.abs(pos[..., 1]) > HALF_W + 1))[m].mean()), 2)
        # 같은 팀 선수끼리 1.5m 안에 붙어 있는 쌍의 평균 개수(몰림)
        cl = []
        for i in range(0, n, 100):
            p = pos[i][m[i]]
            if len(p) > 1:
                dd = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
                cl.append(((dd < 1.5).sum() - len(p)) / 2)
        r["close_pairs_<1.5m"] = round(float(np.mean(cl)), 2) if cl else None
        out[f"team{t}" + (" (ours)" if our_team == t else "")] = r
    return out


def main():
    res = {}
    for f in sys.argv[1:]:
        p = Path(f)
        meta = json.loads((p.parent / f"{p.name}.ours").read_text()) if (p.parent / f"{p.name}.ours").exists() else {}
        res[p.name] = analyze(p, meta.get("ours"))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
