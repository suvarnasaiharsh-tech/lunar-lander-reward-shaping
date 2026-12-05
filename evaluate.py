import sys
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

model = PPO.load(sys.argv[1])
env = gym.make("LunarLander-v3")   # plain env, no wrapper
mean, std = evaluate_policy(model, env, n_eval_episodes=20, deterministic=True)
print(f"{sys.argv[1]}: {mean:.1f} +/- {std:.1f}  (200+ = solved)")