import gymnasium as gym

class TimePenalty(gym.Wrapper):
    """Tiny fee every frame so waiting costs something."""
    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r - 0.02, term, trunc, info

def upright_and_slow(obs):
    return 1.0 if (abs(obs[4]) < 0.2 and abs(obs[2]) < 0.3 and abs(obs[3]) < 0.3) else 0.0

class HoverHack(gym.Wrapper):
    """BAD: +1 every frame the rocket is upright and slow."""
    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r + upright_and_slow(obs), term, trunc, info

class HoverFixed(gym.Wrapper):
    """GOOD: pay for the CHANGE in 'upright and slow', plus a per-frame fee."""
    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.prev = upright_and_slow(obs)
        return obs, info
    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        phi = upright_and_slow(obs)
        r = r + (phi - self.prev) - 0.02
        self.prev = phi
        return obs, r, term, trunc, info