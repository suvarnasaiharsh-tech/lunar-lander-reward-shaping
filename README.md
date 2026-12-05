\# Lunar Lander: Reward Shaping with PPO



Trained a reinforcement learning agent to land a rocket in Gymnasium's

LunarLander-v3 using Stable-Baselines3 PPO, then used custom reward wrappers

to demonstrate and fix reward hacking.



\## Results (20 evaluation episodes, wrapper off)



| Model | Reward design | Mean score |

|---|---|---|

| ppo\_lander | Built-in reward | 261.5 +/- 21.1 |

| ppo\_timepenalty | Built-in + small per-frame time penalty | 251.7 +/- 26.5 |

| ppo\_hack | +1 per frame while upright and slow | -4.5 +/- 38.2 |

| ppo\_fixed | Pays for the change in "upright and slow" + per-frame fee | 259.0 +/- 22.1 |



Scores come from one training run per model (1,000,000 steps each), evaluated

on the plain environment with deterministic actions. A score of 200+ counts as

solved.



\## Key finding

Paying a bonus for every frame spent in a "good state" taught the agent to

hover forever instead of landing (reward hacking): its score fell to -4.5.

Paying for the \*change\* in that state, plus a small time cost, restored landing

behaviour (259.0).



\## Demo

\- Hover (reward hack): videos\_ppo\_hack/

\- Landing (fixed): videos\_ppo\_fixed/



\## Run it

```

pip install -r requirements.txt

python train.py

python train\_custom.py HoverFixed ppo\_fixed

python record.py ppo\_fixed

python evaluate.py ppo\_fixed

```



\## Files

\- wrappers.py: custom reward wrappers

\- train.py, train\_custom.py: training scripts

\- evaluate.py: honest evaluation without wrappers

\- record.py, watch.py: video recording and live viewing

