# scratch_stuck.py (do not commit)
import sys
import config
from src.env import RescueEnv
from src.train import build_learner   # adjust the call to match build_learner's signature

agent = build_learner("qlearning", seed=0)
agent.load(sys.argv[1])               # path to a saved Q-table in results/raw
env = RescueEnv(seed=1)
stuck = []
for ep in range(200):
    state, info = env.reset(seed=1000 + ep)
    trail, done = [], False
    while not done:
        a = agent.act(state, env, explore=False)
        state, r, term, trunc, info = env.step(a)
        trail.append(env.agent_pos)
        done = term or trunc
    if trunc and not term:
        stuck.append((info["delivered"], info["dead_victims"], len(set(trail[-30:])), trail[-1]))
print(len(stuck), "stuck of 200")
for d, dead, distinct, pos in stuck[:15]:
    print(f"delivered={d} dead={dead} distinct_cells_in_last_30_steps={distinct} last_pos={pos}")