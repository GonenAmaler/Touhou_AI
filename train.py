from stable_baselines3 import PPO
from touhou_env import TouhouEnv
import time

print("Starting training...")
env = TouhouEnv(render_mode=None)
model = PPO("MlpPolicy", env, verbose=1)

print ("Training the model...")
model.learn(total_timesteps=100_000)

model.save("Touhou_AI_Model")
env.close()
print("Training completed and model saved as 'Touhou_AI_Model'.")


print("Loading the trained model for evaluation...")
model = PPO.load("Touhou_AI_Model")
vis_env = TouhouEnv(render_mode="human")
obs, info = vis_env.reset()
for _ in range(2000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = vis_env.step(action)
    if terminated or truncated:
        print("AI Died. Resetting the environment...")
        time.sleep(0.01)  
        obs, info = vis_env.reset()

vis_env.close()
     