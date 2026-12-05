import gymnasium as gym
from stable_baselines3 import PPO

model = PPO.load("ppo_lander")
env = gym.make("LunarLander-v3", render_mode="human")
for _ in range(5):
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, _ = env.step(int(action))
        done = term or trunc
env.close()