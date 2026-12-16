# MESSI 11대11 강화학습 에이전트 (`rl/`)

FootballWorld(`src/footballworld`, 수정하지 않음) 위에서 11대11 선수 정책을 학습한다.
흐름: 규칙 정책 모방학습(BC) → PPO → 상대 pool/self-play(자동 리그 루프).
진행 기록은 `PROGRESS.md`, 현재 최고 정책은 `CHAMPION.md`와 `league/state.json`의 마지막 champion.

## 설치
```bash
conda activate rl-class            # Python 3.11, jax[cuda13]
# 환경 변수 (rl-class에 설정되어 있음)
#   JAX_THREEFRY_PARTITIONABLE=0       MESSI seed 재현성에 필요
#   XLA_PYTHON_CLIENT_PREALLOCATE=false
pip install optax flax matplotlib
```
모든 명령은 저장소 루트(`~/projects/MESSI`)에서 실행한다.

## 1. 오프닝(로스터) pool 만들기
오프닝 생성은 느리고 호스트 메모리가 새서 CPU 작업 프로세스로 미리 만든다(워커당 RAM 약 3GB).
```bash
python -m rl.pool --name eval24 --seeds 900000-900023 --all-pairs --workers 3   # 평가용 600개
python -m rl.pool --name train  --seeds 0-39          --all-pairs --workers 2   # 학습용 1,000개
```

## 2. 평가
```bash
# 규칙 전술끼리 전적표
python -m rl.evaluate --players rule:salida_lavolpiana rule:juego_de_posicion rule:gegenpress \
    rule:catenaccio rule:zona_mista --out runs/<이름>/eval.json
python rl/plot_table.py runs/<이름>/eval.json reports/table.png

# 신경망 정책 vs 규칙 전술 + 체크포인트 (seed 24개 × 홈/원정, 전체 90분 managed match)
python -m rl.eval_nn --ckpt champions/<이름>/policy_export.pkl --modes det \
    --opponents salida_lavolpiana juego_de_posicion gegenpress catenaccio zona_mista \
                champions/<다른 이름>/policy_export.pkl --out runs/<이름>/eval.json
```
모드: `det`(최빈 의도, 평균 연속값 — 제출 방식), `stoch`(샘플), `teacher`(같은 조건의 규칙 정책).

## 3. 학습
```bash
# BC (교사: 규칙 gegenpress, DAgger)
python -m rl.bc --out runs/<이름> --batch 256 --T 64 --minutes 90 --hidden 512 512 256 \
    --ring 400000 --select 60000 --dagger-start 0 --dagger-frac 0.75

# PPO (BC에서 시작)
python -m rl.ppo --out runs/<이름> --init <BC ckpt> --batch 512 --T 64 --minutes 60

# 자동 리그 루프 (학습 → 평가 → champion 선정 → 다음 학습 반복, league/state.json에서 이어 감)
nohup python -m rl.league_loop --cycles 10 --hours 4 >> league/loop.log 2>&1 &
```
학습은 `--resume`으로 이어서 실행할 수 있다. 장시간 작업은 `nohup`으로 백그라운드 실행한다.
리그를 중단한 뒤 학습이 끝난 사이클의 평가부터 이어 가려면 `--eval-only-out runs/<그 사이클 폴더>`.

```bash
# 손으로 짠 상대(rl/scripted_opps.py)를 섞은 미세조정 (최종 champion을 만든 명령)
python -m rl.ppo --out runs/<이름> --init <BC ckpt> --init-ppo <시작 ckpt> --critic-warmup 0 --bc-kl 0 \
    --anchor-kl 0.05 --lr 3e-5 --lr-decay-iters 2800 --T 64 --minutes 300 \
    --opp-ckpts <champion export들> --ckpt-frac 0.45 --pool-slots 6 --snapshot-every-min 50 --eval-every-min 0 \
    --central-critic --minibatches 64 --epochs 2 --batch 384 \
    --scripted-opps rule_hoofer rule_shooter bus rule_deep rule_highline rule_tackler --scripted-frac 0.35
```

## 2.5 최종 선택과 크랙 점검
```bash
rl/final_select.sh                       # 새 seed 900024~47: 후보 리그전 → 상위 2개 스타일/강건성/결정적·확률적
python rl/final_summary.py --full        # 승점 행렬과 순위
python -m rl.eval_scripted --ckpt <export> --out <json>   # 손으로 짠 이상한 상대 10종 (random, statue, swarm, bus, ...)
python -m rl.robustness --ckpt <export> --out <json>      # 10명·9명·필드 선수 골키퍼 등
```

## 4. Export와 검증 (제출)
```bash
python -m rl.test_export <ckpt.pkl> <out/policy_export.pkl>   # export + 원래 정책과 같은 행동인지 검증
```
- 순수 함수: `rl.export.make_act(env)(params, obs_si, roster, tactics, team, key, deterministic=True)`
  → 우리 팀 11명의 `(intent[11], continuous[11,7], slots[11])`.
- FootballWorld `PlayerPolicy` 어댑터: `rl.export.NNPlayerPolicy(env, params, team)`.
  감독의 포메이션 정보(`tactics`)는 `apply_management_tactics` 훅으로 갱신된다.
- 리그 제출 폴더: `submissions/1004rbals/` (코드 형식: `policy.py`의 `Policy`, `actor.pkl` = 최종 champion export).
  champion을 바꿀 때는 `cp champions/<이름>/policy_export.pkl submissions/1004rbals/actor.pkl` 후
  `JAX_PLATFORMS=cpu python submissions/validate.py submissions/1004rbals --play 1` (90분 한 경기)로 확인.

## 5. 영상
```bash
python -m rl.render_match --ckpt champions/<이름>/policy_export.pkl --opp gegenpress \
    --seed 900003 --side 0 --steps 6000 --out runs/<이름>/video     # --steps 생략 시 전체 경기
# 상대: --opp-ckpt <export> (신경망), --scripted rule_hoofer (손짠 상대). 경기 지표: python -m rl.analyze_match <폴더>
```

## 구성
| 파일 | 역할 |
|---|---|
| `match_setup.py`, `pool.py` | render_full_match와 같은 오프닝 생성, pool 저장/로드 |
| `vmap_managed.py`, `param_advance.py` | managed batch를 vmap으로(경기별 순차 실행 대신), 파라미터를 경기마다 복사하지 않는 advance |
| `league.py` | 행마다 전술이 다른 리그 러너, 전술별 감독 합성(`MultiPlanManager`) |
| `features.py` | 관측 → 1,056차원 특성(자기 자신 → 우리 팀 → 상대 순, 우리 팀 기준 팀 id/점수) |
| `model.py` | actor(의도 마스킹 categorical + 연속값 Gaussian), critic MLP |
| `train_env.py` | 학습 래퍼: 정책 state 안 궤적 버퍼, 상대 신경망 슬롯, 행 교체 |
| `bc.py`, `ppo.py`, `league_loop.py` | BC, PPO(안정화: dual-clip, 비율 clip, 기준 정책 KL), 자동 리그 |
| `evaluate.py`, `eval_nn.py` | 규칙 전적표, 신경망 평가 |
| `export.py`, `test_export.py`, `render_match.py` | 제출용 export/검증, 영상 |
| `scripted_opps.py`, `eval_scripted.py` | 손으로 짠 이상한 상대 10종(크랙 점검), 평가 |
| `robustness.py`, `final_select.sh`, `final_summary.py`, `analyze_match.py` | 강건성, 최종 선택, 경기 지표 |
