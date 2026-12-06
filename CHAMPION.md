# CHAMPION

현재 제출 가능한 최고 정책. 교체할 때마다 갱신한다. (자동 리그 루프가 `league/state.json`의 마지막 champion을 갱신한다.)

| 항목 | 내용 |
|---|---|
| 정책 | **league_c05_mid** — 새 구조(attention actor + 의도별 연속값, MAPPO critic으로 학습), 결정적 모드 |
| 체크포인트 | `champions/league_c05_mid/policy_export.pkl` (원본 `runs/20261206-0557_league_c05/snap_00583.pkl`) |
| 선택 이유 | 이전 champion(league_c04_final, MLP) 상대 2.40(승 73% 무 21% 패 6%, 골득실 +1.29), 그 전 champion(c01) 상대 2.50, 규칙 전술 5개 전승(평균 3.00, 골득실 +8.7~+10.2) |
| 날짜 | 2026-12-06 |

## 상대별 성적 (상대당 48경기, 평가 seed 900000~900023)
| 상대 | 승 | 무 | 패 | 승점/경기 | 골득실 |
|---|---|---|---|---|---|
| salida_lavolpiana | 1.00 | 0.00 | 0.00 | 3.00 | +10.23 |
| juego_de_posicion | 1.00 | 0.00 | 0.00 | 3.00 | +9.29 |
| gegenpress | 1.00 | 0.00 | 0.00 | 3.00 | +8.88 |
| catenaccio | 1.00 | 0.00 | 0.00 | 3.00 | +9.90 |
| zona_mista | 1.00 | 0.00 | 0.00 | 3.00 | +8.65 |
| league_c04_final (이전 champion) | 0.73 | 0.21 | 0.06 | 2.40 | +1.29 |
| league_c01_final | 0.79 | 0.12 | 0.08 | 2.50 | +2.50 |
| **평균 / 최악** | | | | **2.84 / 2.40** | |

- 검증: 경기별 점수 분포 정상(지난 XLA 버그 같은 행 패턴 없음). 영상(gegenpress 상대 10분): 정상 대형, 상대 골킥 20회·골키퍼 캐치 18회는 모두 우리 슛 압박의 결과.

## 이전 champion
- league_c04_final (`champions/league_c04_final/`, MLP): 규칙 평균 2.98, c01 상대 1.75.
- league_c01_final (`champions/league_c01_final/`): 규칙 평균 2.96, ppo_8h 상대 1.62.
- PPO stab1 (`champions/ppo_stab1/`): pool 평균 2.60, 최악 1.67.

- PPO 3h (`champions/ppo_3h/`): 규칙 평균 2.86, pool 평균 2.45, 최악 1.31.
- PPO 2h (`champions/ppo_2h/`): 규칙 평균 2.39.
- PPO test1h (`champions/ppo_test1h/`): 규칙 평균 2.20.
- BC v3 (`champions/bc_v3/`): 규칙 평균 0.89.
