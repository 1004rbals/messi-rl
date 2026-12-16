# CHAMPION

현재 제출 가능한 최고 정책(최종 제출 후보). 교체할 때마다 갱신한다.

| 항목 | 내용 |
|---|---|
| 정책 | **ft_c29_snap_00759**: c29에서 손짠 상대(롱볼·슛형 등)를 섞어 미세조정한 attention actor, 결정적 모드 |
| 체크포인트 | `champions/ft_c29_snap_00759/policy_export.pkl` (원본 `runs/20261216-0850_ft_scripted/snap_00759.pkl`) |
| 제출 폴더 | `submissions/1004rbals/actor.pkl` = 이 정책 (2026-12-17 교체) |
| 선택 이유 | 새 seed(900024~47) 정식 평가: 규칙 전술 5개 전승, c29와 동급(1.42, 거르기 1.54), c25 상대 1.71(c29는 1.40), 손짠 10종 중 9종 전승(슛형 2.79), 롱볼 팀 1.04(c29 0.88, 실점 4.5→2.5). c29보다 약한 곳이 없다. |
| 날짜 | 2026-12-17 |

## 상대별 성적 (새 seed, 결정적)
| 상대 | 승점/경기 | 골득실 | 경기 수 |
|---|---|---|---|
| 규칙 전술 5개 | 3.00 | +25.2~+27.0 | 각 48 |
| league_c29_snap_00617 (이전 champion) | 1.42 (승 38% 무 29% 패 33%) | +0.17 | 48 |
| league_c25_snap_00299 | 1.71 | +0.67 | 48 |
| 손짠 8종(random, statue, swarm, bus, tackler, noisy, highline, deep) | 3.00 | +17~+40 | 각 24 |
| rule_shooter (슛형) | 2.79 | +6.9 | 48 |
| rule_hoofer (롱볼형) | 1.04 | -0.3 | 48 |

- 남은 약점: 롱볼 팀 상대로 득점이 적다(경기당 약 2골).

## 이전 champion
- league_c29_snap_00617 (`champions/league_c29_snap_00617/`, attention): 리그 마지막 champion, 최종 선택 A 1.90, 스타일 12상대 평균 2.92, 롱볼 팀 0.88.
- league_c25_snap_00299 (`champions/league_c25_snap_00299/`, attention): c24 상대 1.77, c23 상대 1.90, 규칙 전승.
- league_c24_final (`champions/league_c24_final/`, attention): c23 상대 1.62, c22 상대 2.19, 규칙 전승.
- league_c23_snap_00146 (`champions/league_c23_snap_00146/`, attention): c22 상대 1.79, c20 상대 2.06, 규칙 전승.
- league_c22_snap_00604 (`champions/league_c22_snap_00604/`, attention): c20 상대 1.62, c14 상대 1.73, 규칙 전승.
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
