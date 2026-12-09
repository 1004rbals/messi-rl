# CHAMPION

현재 제출 가능한 최고 정책. 교체할 때마다 갱신한다. (자동 리그 루프가 `league/state.json`의 마지막 champion을 갱신한다.)

| 항목 | 내용 |
|---|---|
| 정책 | **league_c14_snap_00467** — 새 구조(attention actor + 의도별 연속값, MAPPO critic으로 학습), 결정적 모드 |
| 체크포인트 | `champions/league_c14_snap_00467/policy_export.pkl` (원본 `runs/20261209-0249_league_c14/snap_00467.pkl`) |
| 선택 이유 | 사이클 14 후보 6개 거르기에서 1위(2.08). 정식 평가: 이전 champion(league_c11_mid) 상대 1.73(승 50% 무 23% 패 27%, 골득실 +1.15), 그 전 champion(c09) 상대 2.33, 규칙 전술 5개 전승(골득실 +20.8~+22.8) |
| 날짜 | 2026-12-09 |

## 상대별 성적 (상대당 48경기, 평가 seed 900000~900023)
| 상대 | 승 | 무 | 패 | 승점/경기 | 골득실 |
|---|---|---|---|---|---|
| 규칙 전술 5개 | 1.00 | 0.00 | 0.00 | 3.00 | +20.8~+22.8 |
| league_c11_mid (이전 champion) | 0.50 | 0.23 | 0.27 | 1.73 | +1.15 |
| league_c09_final | 0.71 | 0.21 | 0.08 | 2.33 | +2.19 |

- 검증: c11 상대 경기별 점수 분포 정상(행 패턴 없음). 학습 정책끼리 경기당 합계 약 13골.

## 이전 champion
- league_c11_mid (`champions/league_c11_mid/`, attention): c09 상대 1.75, 규칙 전승, 강건성 점검 통과(`reports/robustness/c11mid.json`).
- league_c09_final (`champions/league_c09_final/`, attention): c08 상대 2.33, 규칙 전승.
- league_c08_final (`champions/league_c08_final/`, attention): c06 상대 2.10, 규칙 전승.
- league_c06_final (`champions/league_c06_final/`, attention): c05_mid 상대 1.77, 규칙 전승.
- league_c05_mid (`champions/league_c05_mid/`, attention): c04 상대 2.40, 규칙 전승.
- league_c04_final (`champions/league_c04_final/`, MLP): 규칙 평균 2.98, c01 상대 1.75.
- league_c01_final (`champions/league_c01_final/`): 규칙 평균 2.96, ppo_8h 상대 1.62.
- PPO stab1 (`champions/ppo_stab1/`): pool 평균 2.60, 최악 1.67.

- PPO 3h (`champions/ppo_3h/`): 규칙 평균 2.86, pool 평균 2.45, 최악 1.31.
- PPO 2h (`champions/ppo_2h/`): 규칙 평균 2.39.
- PPO test1h (`champions/ppo_test1h/`): 규칙 평균 2.20.
- BC v3 (`champions/bc_v3/`): 규칙 평균 0.89.
