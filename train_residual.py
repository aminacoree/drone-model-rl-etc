"""Train the residual PPO tree-avoidance correction on top of the trail follower.

  python train_residual.py --steps 2000000 --envs 24
  python train_residual.py --steps 1000000 --resume data/checkpoints/residual_policy.zip
  python train_residual.py --safety --steps 2000000 --resume data/checkpoints/residual_policy.zip \
      --out data/checkpoints/residual_policy_safe.zip          # with the depth safety gate in the loop
  python train_residual.py --safety-obs --w-timeout 10 --steps 3000000 --init data/checkpoints/residual_policy.zip \
      --out data/checkpoints/residual_policy_gate.zip          # policy also sees the gate's obstacles
"""
import argparse
from pathlib import Path
import torch
from trailkit.core import config
from trailkit.residual import train_residual, export_onnx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=int, default=2_000_000)
    ap.add_argument('--envs', type=int, default=24)
    ap.add_argument('--out', type=Path, default=Path('data/checkpoints/residual_policy.zip'))
    ap.add_argument('--resume', type=Path)
    ap.add_argument('--tensorboard', type=Path)
    ap.add_argument('--safety', action='store_true', help='train with the depth safety gate in the loop')
    ap.add_argument('--safety-obs', action='store_true', help='gate in the loop and its obstacle points as a policy input')
    ap.add_argument('--init', type=Path, help='start from these weights (extra input channels start at zero)')
    ap.add_argument('--w-timeout', type=float, default=0., help='penalty for running out of time (stuck)')
    ap.add_argument('--w-gate', type=float, default=.15, help='per-step penalty for being slowed by the gate')
    a = ap.parse_args()
    cfg = config()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    train_residual(cfg, a.out, a.steps, a.envs, a.resume, 'cuda' if torch.cuda.is_available() else 'cpu',
                   str(a.tensorboard) if a.tensorboard else None, a.init,
                   **(dict(safety='obs' if a.safety_obs else 'loop', w_timeout=a.w_timeout, w_gate=a.w_gate)
                      if (a.safety or a.safety_obs) else {}))
    print('exported', export_onnx(a.out, a.out.with_suffix('.onnx'), cfg))


if __name__ == '__main__':
    main()
