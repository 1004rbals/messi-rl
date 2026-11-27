# PROGRESS

날짜별로 한 일, 결과, 결정과 이유를 한두 줄씩 남긴다. 계획 자체는 `CLAUDE.md` 참고.

## 2026-11-27
- 프로젝트 시작: `project` 브랜치 생성, `CLAUDE.md`/`PROGRESS.md`/`CHAMPION.md` 추가, `runs/`는 `.gitignore`.
- 백업 원격 `backup`(비공개 GitHub `messi-rl`) 연결, 첫 push.
- Step 0 완료 (`reports/step0.md`). 라이브러리 배치(lax.map)는 경기를 순차 실행해서 B를 늘려도 62 step/s 그대로다. `rl/vmap_managed.py`로 vmap으로 바꾸니 managed 경로가 B=512에서 12,000 step/s, B=1024에서 17,400 step/s.
- 전체 경기 1회: 단독 15분, 256경기 동시 32.5분. 경기당 골 약 3개라 보상이 희소하다.
- 오프닝 생성이 경기당 5.7초, RAM 75MB 누수 → CPU 프로세스로 로스터 pool을 미리 만들고 경기 key만 새로 쓰기로 결정.
- 제안: 처음부터 전체 90분 managed match로 학습(B=512, chunk 50~100, PPO 구간 128 step). 사용자 확인 대기.

## 2026-11-27 (Step 1)
- 사용자 확인: 처음부터 전체 90분 경기로 학습, Step 0 제안 예산대로 진행.
- 오프닝 pool(`rl/pool.py`), 행별 전술 리그 러너(`rl/league.py`, 원래 러너와 비트 단위 동치 확인), 평가 스크립트, 특성 인코딩(1,056차원), actor/critic, 학습 래퍼(정책 state 안 궤적 버퍼, 행 교체) 완성.
- 결정: critic은 global_state_view 대신 선수 관측 특성을 쓴다. 정책 안에서 전역 상태를 얻을 수 없고, 관측이 이미 전체 정보이기 때문.
- 규칙 전술 전적표(600경기): gegenpress가 가장 강함(평균 승점 1.92, 최악 1.56) → 첫 번째 목표 상대. catenaccio가 가장 약함(0.70). 선축 편향 없음(team0 승 34%, 패 37%).
- 접촉 의도는 공 근처에서만 가능해서 MOVE가 99.1%. BC에서 PASS/SHOT/연속값 가중치 보정이 중요하다.
