#!/bin/bash
# 최종 champion 선택 (reports/final_selection_plan.md). 새 seed 900024~900047, 결정적 모드.
# 단계 A: 후보 리그전(2개 작업 병렬) → rl/final_summary.py로 상위 2개 → 단계 B(스타일+규칙), C(강건성), D(결정적/확률적)
set -u
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate rl-class
O=runs/final_select; S=900024-900047
while pgrep -f "^[^ ]*python[^ ]* -m rl.ppo" >/dev/null; do sleep 30; done
C=(champions/league_c20_snap_00611/policy_export.pkl champions/league_c22_snap_00604/policy_export.pkl
   champions/league_c23_snap_00146/policy_export.pkl champions/league_c24_final/policy_export.pkl
   champions/league_c25_snap_00299/policy_export.pkl champions/league_c29_snap_00617/policy_export.pkl)
[ -f runs/20261215-0842_league_c30/ckpt.pkl ] && C+=(runs/20261215-0842_league_c30/ckpt.pkl)
printf "%s\n" "${C[@]}" > $O/candidates.txt
n=${#C[@]}
# 작업 i: C[i] vs C[i+1..]. 쌍 수가 비슷하도록 두 줄로 나눔(0,n-2,2,..) / (1,n-3,...)
run_rr() { for i in "$@"; do opp=("${C[@]:$((i+1))}"); [ ${#opp[@]} -eq 0 ] && continue
  python -m rl.eval_nn --ckpt "${C[$i]}" --opponents "${opp[@]}" --seeds $S --modes det --out $O/rr_$i.json > $O/rr_$i.log 2>&1; done; }
read -r -a L1 <<< "$(python3 -c "n=$n;l=[[],[]];w=[0,0]
for i in range(n-1):
    k=w.index(min(w));l[k].append(i);w[k]+=n-1-i
print(*l[0])")"
read -r -a L2 <<< "$(python3 -c "n=$n;l=[[],[]];w=[0,0]
for i in range(n-1):
    k=w.index(min(w));l[k].append(i);w[k]+=n-1-i
print(*l[1])")"
echo "A start $(date) L1=${L1[*]} L2=${L2[*]}"
run_rr "${L1[@]}" & sleep 90; run_rr "${L2[@]}" & wait
python rl/final_summary.py > $O/summary_A.txt; cat $O/summary_A.txt
mapfile -t TOP < <(grep '^TOP' $O/summary_A.txt | awk '{print $2}')
G=(champions/bc_v3/policy_export.pkl champions/ppo_3h/policy_export.pkl champions/ppo_8h/policy_export.pkl
   champions/league_c04_final/policy_export.pkl champions/league_c06_final/policy_export.pkl champions/league_c09_final/policy_export.pkl
   champions/league_c14_snap_00467/policy_export.pkl)
R=(salida_lavolpiana juego_de_posicion gegenpress catenaccio zona_mista)
echo "B start $(date) TOP=${TOP[*]}"
for k in 0 1; do python -m rl.eval_nn --ckpt "${TOP[$k]}" --opponents "${R[@]}" "${G[@]}" --seeds $S --modes det --out $O/B_$k.json > $O/B_$k.log 2>&1 & sleep 90; done; wait
echo "C start $(date)"
for k in 0 1; do python -m rl.robustness --ckpt "${TOP[$k]}" --ckpt-opps "${TOP[$((1-k))]}" --seeds 900024-900035 --out $O/C_$k.json > $O/C_$k.log 2>&1; done
echo "D start $(date)"
python -m rl.eval_nn --ckpt "${TOP[0]}" --opponents "${TOP[1]}" gegenpress --seeds $S --modes det stoch --out $O/D.json > $O/D.log 2>&1
python rl/final_summary.py --full > $O/summary_full.txt
echo "done $(date)"
