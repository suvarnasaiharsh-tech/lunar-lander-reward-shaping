import gymnasium as gym

env = gym.make("LunarLander-v3", render_mode="human")
obs, info = env.reset(seed=0)
for i in range(500):
    obs, r, terminated, truncated, info = env.step(env.action_space.sample())
    if i % 50 == 0:
        print(obs.round(2), round(r, 2))
    if terminated or truncated:
        obs, info = env.reset()
env.close()