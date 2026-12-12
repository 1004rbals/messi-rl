# CHAMPION

현재 제출 가능한 최고 정책. 교체할 때마다 갱신한다. (자동 리그 루프가 `league/state.json`의 마지막 champion을 갱신한다.)

| 항목 | 내용 |
|---|---|
| 정책 | **league_c22_snap_00604**: attention actor + 의도별 연속값, MAPPO critic으로 학습, 결정적 모드 |
| 체크포인트 | `champions/league_c22_snap_00604/policy_export.pkl` (원본 `runs/20261212-0950_league_c22/snap_00604.pkl`) |
| 제출 폴더 | `submissions/1004rbals/actor.pkl` = 이 정책 (2026-12-13 교체) |
| 선택 이유 | 사이클 22 거르기 1위(1.83). 정식 평가: 이전 champion c20 상대 1.62(승 46% 무 25% 패 29%, 골득실 +0.65), c14 상대 1.73, 규칙 전술 5개 전승(골득실 +24.5~+28.7). **차이가 근소하므로 12/15 최종 선택에서 c20과 더 많은 seed로 다시 비교** |
| 날짜 | 2026-12-13 |

## 상대별 성적 (상대당 48경기, 평가 seed 900000~900023, 홈/원정 교대)
| 상대 | 승 | 무 | 패 | 승점/경기 | 골득실 |
|---|---|---|---|---|---|
| 규칙 전술 5개 | 1.00 | 0.00 | 0.00 | 3.00 | +24.5~+28.7 |
| league_c20_snap_00611 (이전 champion) | 0.46 | 0.25 | 0.29 | 1.62 | +0.65 |
| league_c14_snap_00467 | 0.50 | 0.23 | 0.27 | 1.73 | +1.69 |

- 검증: c20 상대 홈 12승 6무 6패, 원정 10승 6무 8패. 홈/원정 모두 우세하고 이상 패턴 없음.

## 이전 champion
- league_c20_snap_00611 (`champions/league_c20_snap_00611/`, attention): c14 상대 1.90, c11 상대 2.10, 규칙 전승.
- league_c14_snap_00467 (`champions/league_c14_snap_00467/`, attention): c11 상대 1.73, 규칙 전승, 스타일 점검(과거 정책 6개 상대 모두 2.3 이상) 통과.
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
