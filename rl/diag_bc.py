"""BC 진단: 신경망이 뛰는 상황에서 신경망 행동 vs 같은 상황의 교사(규칙) 행동 비교."""
import sys
import jax, jax.numpy as jnp, numpy as np
from footballworld import FootballWorld
from rl.bc import N_FEAT, make_sampler
from rl.eval_nn import load_actor
from rl.pool import parse_seeds
from rl.train_env import TrainEnv

ckpt = sys.argv[1]
act_rule = len(sys.argv) > 2 and sys.argv[2] == "teacher"
env = FootballWorld()
actor, _ = load_actor(ckpt)
te = TrainEnv(env, actor, N_FEAT, 32, 300, make_sampler("train", parse_seeds("0-39"), "gegenpress"))
te.reset(actor, actor)
te.set_params(actor, actor, deterministic=True, act_rule=act_rule)
seg = te.run_segment()
b = seg.buf
m = b.active
nn_c, r_c = b.cont[m], b.rule_cont[m]
clip = np.clip(nn_c, -1, 1)
mv_nn, mv_r = np.linalg.norm(clip[:, :2], axis=1), np.linalg.norm(r_c[:, :2], axis=1)
print("mode", "teacher acts" if act_rule else "NN acts (deterministic)")
print("|move| NN mean %.3f  teacher mean %.3f" % (mv_nn.mean(), mv_r.mean()))
print("|move| quantiles NN", np.quantile(mv_nn, [.1, .5, .9]).round(3), "teacher", np.quantile(mv_r, [.1, .5, .9]).round(3))
cos = (clip[:, :2] * r_c[:, :2]).sum(1) / (mv_nn * mv_r + 1e-6)
print("move direction cosine (teacher |move|>0.3): mean %.3f, frac<0: %.3f" % (cos[mv_r > .3].mean(), (cos[mv_r > .3] < 0).mean()))
print("per-dim MSE", ((clip - r_c) ** 2).mean(0).round(4), " teacher var", r_c.var(0).round(4))
print("per-dim mean NN", clip.mean(0).round(3), "teacher", r_c.mean(0).round(3))
print("intent NN", np.bincount(b.intent[m], minlength=6), "teacher", np.bincount(b.rule_intent[m], minlength=6))
agree = (b.intent[m] == b.rule_intent[m]); multi = b.avail[m].sum(-1) > 1
print("intent agreement when >1 available: %.3f" % agree[multi].mean())
# 골키퍼(우리 팀 슬롯 0이 보통 GK) 따로
gk = np.zeros_like(m); gk[:, :, 0] = True; gm = m & gk
print("GK |move| NN %.3f teacher %.3f" % (np.linalg.norm(np.clip(b.cont[gm][:, :2], -1, 1), axis=1).mean(), np.linalg.norm(b.rule_cont[gm][:, :2], axis=1).mean()))
print("score after 300 steps (ours, opp) mean", seg.final_score.mean(0), "ball_x mean", b.ball_x.mean())
