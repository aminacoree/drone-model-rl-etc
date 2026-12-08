"""Task 5: RL correction for trees on top of the geometric trail follower.

The follower (trailkit/follow.py) keeps the drone on the trail centre. The PPO policy outputs a
*correction* to that guidance instead of raw velocities:

    a[0] -> lateral offset of the tracked line from the trail centre, +-OFFSET_M (right positive)
    a[1] -> forward speed scale, min(1, 1 + a[1])  (negative values slow down / stop)
    a[2] -> yaw-rate residual, +-YAW_RES (normalized)

so a = 0 reproduces the follower exactly (the action head is zero-initialised). Offsetting the
tracked line gives temporally consistent avoidance manoeuvres that a per-step velocity residual
cannot explore easily.

Observation: the 6-channel BEV plus an ego-motion-compensated occupancy memory channel (obstacles
that already left the camera view), the env state, a follower trail descriptor and the previous
action. Training-only shaping uses simulator oracle clearance; it is never used at inference.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor

from .env import TrailEnv
from .follow import TrailFollower, FollowerParams, OCCUPIED
from .memory import OccupancyMemory, ego_delta

OFFSET_M = 1.5
YAW_RES = .4
MAP_CHANNELS = 7
STATE_DIM = 12 + 5 + 3          # env state + follower descriptor + previous action


def base_follower(cfg):
    # no built-in obstacle slowdown: avoiding trees is the policy's job
    return TrailFollower(cfg, FollowerParams(obstacle_slowdown=False))


class Corrector:
    """Stateful follower + memory + action mapping shared by training env and deployment.

    gate (trailkit.safety.SafetyGate, optional): the depth speed gate is part of the controller. Its
    obstacle points become an extra map channel (the policy sees what the gate will brake for) and
    every command goes through it."""
    def __init__(self, cfg, gate=None):
        self.follower = base_follower(cfg)
        self.memory = OccupancyMemory(cfg)
        self.gate = gate
        self.reset()

    def reset(self):
        self.follower.reset(); self.memory.reset()
        if self.gate is not None:
            self.gate.reset(inner=False)
        self.prev = np.zeros(3, np.float32)

    def observe(self, obs, delta=None, frames=None):
        """Update follower + memory (+ gate) with a new raw observation; return the policy observation."""
        self.follower.update(obs)
        mem = self.memory.update(obs['map'][OCCUPIED] > .5, delta)
        self.raw = obs
        maps = [obs['map'], mem[None]]
        if self.gate is not None:
            self.gate.update(obs, delta, frames)
            maps.append(self.gate.raster()[None])
        return {'map': np.concatenate(maps).astype(np.float32),
                'state': np.concatenate([obs['state'], self.follower.descriptor(), self.prev]).astype(np.float32)}

    def act(self, a):
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        self.prev = a
        cmd = self.follower.command(self.raw, OFFSET_M * float(a[0]), min(1., 1. + float(a[1])))
        cmd[2] = np.clip(cmd[2] + YAW_RES * a[2], -1, 1)
        if self.gate is not None:
            cmd = self.gate.filter(self.raw, cmd, update=False)
        return cmd


def _spaces(cfg, channels=MAP_CHANNELS):
    n = cfg['map']['size']
    return spaces.Dict({'map': spaces.Box(-1, 1, (channels, n, n), np.float32),
                        'state': spaces.Box(-10, 10, (STATE_DIM,), np.float32)})


class ResidualEnv(gym.Wrapper):
    def __init__(self, env, cfg, w_offset=.02, w_yaw=.01, w_clear=1., safe_margin=.45, odom_noise=(.02, .005),
                 safety=False, w_gate=.15, w_timeout=0.):
        """safety: False | 'loop' | 'obs'.
        'loop': the depth speed gate (trailkit/safety.py) sits between the policy and the drone, as in
                deployment; every step it has to slow the command down costs w_gate * (1 - scale).
        'obs':  as 'loop', and the gate is part of the Corrector, so its obstacle points are an extra
                map channel the policy sees.
        w_timeout: penalty for an episode that runs out of time (stuck in front of an obstacle)."""
        super().__init__(env)
        from .safety import SafetyGate
        if safety is True:
            safety = 'loop'
        self.c = Corrector(cfg, SafetyGate(cfg) if safety == 'obs' else None)
        self.gate = SafetyGate(cfg) if safety == 'loop' else None
        self.w_gate, self.w_timeout = w_gate, w_timeout
        self.observation_space = _spaces(cfg, MAP_CHANNELS + (safety == 'obs'))
        self.action_space = spaces.Box(-1, 1, (3,), np.float32)
        self.w_offset, self.w_yaw, self.w_clear, self.safe_margin, self.odom_noise = \
            w_offset, w_yaw, w_clear, safe_margin, odom_noise

    def _pose(self):
        e = self.env.unwrapped
        return e.pos.copy(), float(e.yaw)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.c.reset()
        self.pose = self._pose()
        if self.gate is not None:
            self.gate.reset(inner=False); self.gate_pose = self.pose
        return self.c.observe(obs, None, getattr(self.env.unwrapped, 'last_frames', None)), info

    def step(self, a):
        e = self.env.unwrapped
        cmd = self.c.act(a)
        scale = 1.
        if self.gate is not None:
            pose = self._pose()
            d = ego_delta(*self.gate_pose, *pose); self.gate_pose = pose
            cmd = self.gate.filter(self.c.raw, cmd, d, getattr(e, 'last_frames', None))
            scale = self.gate.scale
        elif self.c.gate is not None:
            scale = self.c.gate.scale
        obs, r, term, trunc, info = self.env.step(cmd)
        pose = self._pose()
        delta = ego_delta(*self.pose, *pose)
        if self.odom_noise:                                   # odometry is never perfect
            rng = e.np_random
            delta = delta + np.array([*rng.normal(0, self.odom_noise[0], 2), rng.normal(0, self.odom_noise[1])])
        self.pose = pose
        margin = e.scene.clearance(e.pos, e.half) - e.radius  # oracle, training only
        a = self.c.prev
        r -= self.w_clear * max(0., self.safe_margin - margin) / self.safe_margin
        r -= self.w_offset * float(a[0] ** 2) + self.w_yaw * float(a[2] ** 2)
        r -= self.w_gate * (1. - scale)
        if trunc and not term:
            r -= self.w_timeout
        return self.c.observe(obs, delta, getattr(e, 'last_frames', None)), r, term, trunc, dict(info, clearance_margin=float(margin), gate_scale=float(scale))


class ResidualEncoder(BaseFeaturesExtractor):
    """BEV CNN (keeps spatial layout) + state MLP. Input sizes are read from the observation space."""
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        c = observation_space['map'].shape[0]
        k = observation_space['state'].shape[0]
        self.conv = nn.Sequential(nn.Conv2d(c, 32, 5, 2, 2), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(64, 32, 3, 2, 1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, *observation_space['map'].shape)).shape[1]
        self.state = nn.Sequential(nn.Linear(k, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(flat + 64, features_dim), nn.ReLU())

    def forward(self, o):
        return self.head(torch.cat([self.conv(o['map']), self.state(o['state'])], 1))


def make_env(cfg, rank, seed_offset=1000000, **kw):
    def thunk():
        import cv2
        torch.set_num_threads(1); cv2.setNumThreads(1)
        env = ResidualEnv(TrailEnv(cfg, seed_offset=seed_offset), cfg, **kw)
        env.reset(seed=cfg['seed'] * 1000 + rank)
        return env
    return thunk


def new_model(env, cfg, device='auto', tb=None):
    model = PPO('MultiInputPolicy', env, n_steps=256, batch_size=1024, n_epochs=8, learning_rate=3e-4,
                gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=0., vf_coef=.5, max_grad_norm=.5,
                policy_kwargs=dict(features_extractor_class=ResidualEncoder, log_std_init=-.7,
                                   net_arch=dict(pi=[128, 64], vf=[256, 128])),
                seed=cfg['seed'], device=device, verbose=1, tensorboard_log=tb)
    with torch.no_grad():                    # start exactly at the follower
        model.policy.action_net.weight.zero_(); model.policy.action_net.bias.zero_()
    return model


def init_from(model, path):
    """Copy weights from an older policy. Extra input channels of the first conv start at zero, so the
    new policy starts out acting exactly like the old one."""
    old = PPO.load(str(path), device='cpu').policy.state_dict()
    new = model.policy.state_dict()
    for k, v in new.items():
        w = old.get(k)
        if w is None:
            continue
        if w.shape == v.shape:
            new[k] = w.clone()
        elif w.dim() == 4 and w.shape[0] == v.shape[0] and w.shape[2:] == v.shape[2:] and w.shape[1] < v.shape[1]:
            pad = torch.zeros_like(v); pad[:, :w.shape[1]] = w; new[k] = pad
        else:
            raise ValueError(f'cannot transfer {k}: {tuple(w.shape)} -> {tuple(v.shape)}')
    model.policy.load_state_dict(new)
    return model


def train_residual(cfg, out, steps=2_000_000, n_envs=24, checkpoint=None, device='auto', tb=None, init=None, **env_kw):
    out = Path(out)
    vec = SubprocVecEnv([make_env(cfg, i, **env_kw) for i in range(n_envs)]) if n_envs > 1 \
        else DummyVecEnv([make_env(cfg, 0, **env_kw)])
    vec = VecMonitor(vec)
    model = PPO.load(checkpoint, env=vec, device=device) if checkpoint else new_model(vec, cfg, device, tb)
    if init and not checkpoint:
        init_from(model, init)
    cb = CheckpointCallback(max(steps // 10 // n_envs, 1), str(out.parent / f'{out.stem}_ckpt'), out.stem)
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=checkpoint is None)
    model.save(str(out))
    vec.close()
    return model


class ResidualController:
    """Deployment: follower + memory + policy (SB3 .zip or exported .onnx).
    Call with the raw observation and, if available, odometry pose (pos xy, yaw) for the memory."""
    uses_pose = True

    def __init__(self, cfg, policy, gate=None):
        self.c = Corrector(cfg, gate)
        self.policy = policy
        self.pose = None
        self.last_action = np.zeros(3, np.float32)

    @property
    def follower(self):
        return self.c.follower

    @classmethod
    def load(cls, cfg, path):
        path = Path(path)
        if path.suffix == '.onnx':
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=ort.get_available_providers())
            channels = sess.get_inputs()[0].shape[1]
            def policy(o):
                return sess.run(None, {'bev': o['map'][None], 'state': o['state'][None]})[0][0]
        else:
            model = PPO.load(str(path), device='cpu')
            channels = model.observation_space['map'].shape[0]
            def policy(o):
                return model.predict(o, deterministic=True)[0]
        gate = None
        if channels == MAP_CHANNELS + 1:          # trained with the safety gate as an input: it is built in
            from .safety import SafetyGate
            gate = SafetyGate(cfg)
        return cls(cfg, policy, gate)

    def reset(self):
        self.c.reset(); self.pose = None

    @property
    def gate(self):
        return self.c.gate

    def __call__(self, obs, pose=None, env=None, frames=None):
        if env is not None:                                    # simulator: use its pose as odometry
            pose = (env.pos.copy(), float(env.yaw))
            frames = getattr(env, 'last_frames', None)
        delta = ego_delta(*self.pose, *pose) if (pose is not None and self.pose is not None) else None
        self.pose = pose
        a = np.asarray(self.policy(self.c.observe(obs, delta, frames)), np.float32)
        self.last_action = a
        return self.c.act(a)


class _Actor(nn.Module):
    def __init__(self, policy):
        super().__init__(); self.p = policy
    def forward(self, bev, state):
        f = self.p.extract_features({'map': bev, 'state': state})
        if isinstance(f, tuple): f = f[0]
        return self.p.action_net(self.p.mlp_extractor.forward_actor(f)).clamp(-1, 1)


def export_onnx(zip_path, onnx_path, cfg):
    import onnxruntime as ort
    policy = PPO.load(str(zip_path), device='cpu').policy.eval()
    actor = _Actor(policy).eval()
    space = policy.observation_space
    bev, state = torch.rand(1, *space['map'].shape), torch.randn(1, *space['state'].shape)
    torch.onnx.export(actor, (bev, state), str(onnx_path), input_names=['bev', 'state'], output_names=['residual'],
                      opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    with torch.no_grad():
        ref = actor(bev, state).numpy()
    np.testing.assert_allclose(sess.run(None, {'bev': bev.numpy(), 'state': state.numpy()})[0], ref, atol=1e-4, rtol=1e-3)
    return onnx_path
