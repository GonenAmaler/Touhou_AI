import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import sys

class TouhouEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}
    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.screen_size = 400
        self.num_bullets = 20
        self.action_space = spaces.Discrete(9)
        self.observation_space = spaces.Box(
            low = -400.0,
            high = float(self.screen_size),
            shape = (2 + self.num_bullets * 2,),
            dtype = np.float32
        )
        self.window = None
        self.clock = None

    def reset(self, seed=None, options=None):  
        super().reset(seed=seed)
        self.player_pos = np.array([200.0, 380.0])
        self.bullets = np.zeros((self.num_bullets, 2), dtype=np.float32)
        self.bullets[:, 0] = self.np_random.uniform(0, self.screen_size, size=self.num_bullets)
        self.bullets[:, 1] = self.np_random.uniform(-400, 0, size=self.num_bullets)
        return self._get_obs(), {}

    def step(self, action):
        speed = 5.0
        if action >= 5:
            speed = 2.0
            action -= 4
        if action == 1: self.player_pos[1] += speed
        elif action == 2: self.player_pos[1] -= speed
        elif action == 3: self.player_pos[0] -= speed
        elif action == 4: self.player_pos[0] += speed
        self.player_pos = np.clip(self.player_pos, 0, self.screen_size)
        self.bullets[:, 1] += 6.0
        off_screen = self.bullets[:, 1] > self.screen_size
        num_off_screen = np.sum(off_screen)
        if num_off_screen > 0:
            self.bullets[off_screen, 0] = self.np_random.uniform(0, self.screen_size, size=num_off_screen)
            self.bullets[off_screen, 1] = self.np_random.uniform(-50, 0, size=num_off_screen)
        distances = np.linalg.norm(self.bullets - self.player_pos, axis=1)
        terminated = False
        reward = 1.0
        if np.any(distances < 10.0):
            terminated = True
            reward = -100.0
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, False, {}

    def _get_obs(self):
        return np.concatenate((self.player_pos, self.bullets.flatten())).astype(np.float32)

    def render(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.screen_size, self.screen_size))
            self.clock = pygame.time.Clock()
            pygame.display.set_caption("Touhou Environment")

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
        self.window.fill((20, 20, 20))
        for bullet in self.bullets:
            if bullet[1] > 0:
                pygame.draw.circle(self.window, (255, 0, 0), bullet.astype(int), 8)
                pygame.draw.circle(self.window, (255, 255, 255), self.player_pos.astype(int), 4)

        player_rect = pygame.Rect(0, 0, 20, 20)
        player_rect.center = self.player_pos.astype(int)
        pygame.draw.rect(self.window, (0, 128, 255), player_rect)
        pygame.draw.circle(self.window, (255, 255, 0), self.player_pos.astype(int), 5)

        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

        def close(self):
            if self.window is not None:
                pygame.quit()
        

if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    env = TouhouEnv(render_mode="human")
    check_env(env)
    print("Environment is valid and ready to use.")

    obs,info = env.reset()
    total_reward = 0.0
    episodes = 0
    episode_length = 0
    while episodes < 20:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        episode_length += 1
        if terminated or truncated:
            print(f"Episode ended after {episode_length + 1} steps with total reward: {total_reward}")
            obs, info = env.reset()
            total_reward = 0.0
            episode_length = 0
            episodes += 1
    env.close()    