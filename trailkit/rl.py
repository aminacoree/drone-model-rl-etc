import numpy as np, torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
from .env import TrailEnv,baseline
class Encoder(BaseFeaturesExtractor):
    def __init__(self,observation_space,features_dim=128):
        super().__init__(observation_space,features_dim);
        self.conv=nn.Sequential(nn.Conv2d(6,16,5,2,2),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten()); 
        self.head=nn.Sequential(nn.Linear(32*4*4+12,features_dim),nn.ReLU())
    def forward(self,o):return self.head(torch.cat([self.conv(o['map']),o['state']],1))
def train_policy(cfg,out,steps=None,checkpoint=None,predictor=None):
    # notebook-safe vectorization; use scripts for subprocess benchmarking
    n=1 if predictor is not None else cfg['rl']['n_envs'];env=DummyVecEnv([lambda:TrailEnv(cfg,predictor=predictor) for _ in range(n)]);env.seed(cfg['seed']); model=PPO.load(checkpoint,env=env,device='cpu') if checkpoint else PPO('MultiInputPolicy',env,policy_kwargs=dict(features_extractor_class=Encoder,net_arch=dict(pi=[64,64],vf=[64,64])),n_steps=256,batch_size=64,learning_rate=3e-4,device='cpu',seed=cfg['seed'],verbose=1)
    model.learn(total_timesteps=steps or cfg['rl']['steps'],reset_num_timesteps=checkpoint is None);model.save(str(out));env.close();return model
def evaluate_episode(cfg, model=None, episode=0, predictor=None, first_seed=7000, observer=None):
    env = TrailEnv(cfg, predictor=predictor, seed_offset=2000000, capture_rgb=observer is not None)
    obs, _ = env.reset(seed=first_seed + episode)
    errors, reward = [], 0.0
    terminated = truncated = False
    if observer is not None:
        observer(env, obs, None, None, reward)
    while not (terminated or truncated):
        action = baseline(obs, cfg) if model is None else model.predict(obs, deterministic=True)[0]
        obs, step_reward, terminated, truncated, info = env.step(action)
        reward += step_reward
        errors.append(info['lateral_error'])
        if observer is not None:
            observer(env, obs, action, step_reward, reward)
    env.close()
    end_reason = ('collision' if info['collision'] else 'success' if info['success']
                  else 'lost trail' if terminated else 'timeout')
    return dict(method='baseline' if model is None else 'PPO', episode=episode,
                success=info['success'], collision=info['collision'],
                mean_error_m=float(np.mean(errors)), progress_m=info['progress'], reward=reward,
                steps=len(errors), end_reason=end_reason)


def compare(cfg, model=None, episodes=20, predictor=None):
    controllers = [None] if model is None else [None, model]
    return [evaluate_episode(cfg, controller, episode, predictor)
            for controller in controllers for episode in range(episodes)]
