import gymnasium as gym
from gymnasium import spaces
import numpy as np

class TouhouEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low = np.array([0,0,0,0]),
            high = np.array([400,400,400,400]),
            dtype = np.float32
        )

    def reset(self, seed=None, options=None):  
        super().reset(seed=seed)
        self.player_pos = np.array([200.0, 10.0])
        self.bullet_pos = np.array([200.0, 390.0])
        obs = np.concatenate((self.player_pos, self.bullet_pos)).astype(np.float32)
        info = {}
        return obs, info

    def step(self, action):
        speed = 5.0
        if action == 1: self.player_pos[1] += speed
        elif action == 2: self.player_pos[1] -= speed
        elif action == 3: self.player_pos[0] -= speed
        elif action == 4: self.player_pos[0] += speed
        self.player_pos = np.clip(self.player_pos, 0, 400)
        self.bullet_pos[1] -= 10.0

        if self.bullet_pos[1] < 0:
            self.bullet_pos = np.array([np.random.uniform(0, 400), 390.0])
        distance = np.linalg.norm(self.player_pos - self.bullet_pos)
        terminated = False
        truncated = False
        reward = 1.0
        if distance < 5.0:
            terminated = True
            reward = -100.0
        obs = np.concatenate((self.player_pos, self.bullet_pos)).astype(np.float32)
        info = {}
        return obs, reward, terminated, truncated, info


from gymnasium.utils.env_checker import check_env

env = TouhouEnv()
check_env(env, warn=True)
print("Environment is valid and ready to use.")

obs,info = env.reset()
total_reward = 0.0
episodes = 0
episode_length = 0
while episodes < 3:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    episode_length += 1
    if terminated or truncated:
        print(f"Episode ended after {episode_length + 1} steps with total reward: {total_reward}")
        obs, info = env.reset()
        total_reward = 0.0
        episodes += 1    