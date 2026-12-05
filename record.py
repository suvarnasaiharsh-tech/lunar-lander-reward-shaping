import sys
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

name = sys.argv[1] if len(sys.argv) > 1 else "ppo_lander"
model = PPO.load(name)
env = RecordVideo(gym.make("LunarLander-v3", render_mode="rgb_array"),
                  video_folder=f"videos_{name}", episode_trigger=lambda e: True,
                  name_prefix=name)
for _ in range(3):
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, _ = env.step(int(action))
        done = term or trunc
env.close()