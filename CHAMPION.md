# CHAMPION

현재 제출 가능한 최고 정책. 교체할 때마다 갱신한다. (2026-11-30부터 자동 리그 루프가 `league/state.json`의 마지막 champion을 갱신한다. 이 파일은 사람이 볼 때 갱신.)

| 항목 | 내용 |
|---|---|
| 정책 | **PPO 8h** (stab1에서 안정화 설정 + 상대 pool 40%로 8시간, 2,725 iteration), 결정적 모드 |
| 체크포인트 | `champions/ppo_8h/policy_export.pkl` (원본 `runs/20261129-1702_ppo_stab_8h/ckpt.pkl`) |
| 선택 이유 | stab1 직접 대결 1.54(승 40% 무 35% 패 25%), ppo_3h 상대 1.88, 규칙 평균 2.93(stab1 2.88). 학습 중 2시간 스냅샷(stab1 상대 1.83)과의 직접 대결에서 2.15(승 52% 패 19%)로 더 강함. 자동 규칙(직접 대결 ≥1.6)은 못 넘었지만 추가 증거로 수동 승격 |
| 날짜 | 2026-11-30 |

## 상대별 성적 (상대당 48경기, 평가 seed 900000~900023)
| 상대 | 승 | 패 | 승점/경기 | 골득실 |
|---|---|---|---|---|
| salida_lavolpiana | 0.96 | 0.02 | 2.90 | +4.00 |
| juego_de_posicion | 0.96 | 0.00 | 2.92 | +3.96 |
| gegenpress | 0.98 | 0.00 | 2.96 | +3.81 |
| catenaccio | 1.00 | 0.00 | 3.00 | +4.25 |
| zona_mista | 0.94 | 0.00 | 2.88 | +3.60 |
| ppo_3h | 0.50 | 0.12 | 1.88 | +0.75 |
| ppo_stab1 (이전 champion) | 0.40 | 0.25 | 1.54 | +0.27 |
| 8h 학습의 2시간 스냅샷 | 0.52 | 0.19 | 2.15 | +0.50 |

## 이전 champion
- PPO stab1 (`champions/ppo_stab1/`): pool 평균 2.60, 최악 1.67.

- PPO 3h (`champions/ppo_3h/`): 규칙 평균 2.86, pool 평균 2.45, 최악 1.31.
- PPO 2h (`champions/ppo_2h/`): 규칙 평균 2.39.
- PPO test1h (`champions/ppo_test1h/`): 규칙 평균 2.20.
- BC v3 (`champions/bc_v3/`): 규칙 평균 0.89.
