"""Evaluate saved controllers on matched, held-out simulator episodes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import cv2
import torch
from stable_baselines3 import PPO

from trailkit.core import config, write_json
from trailkit.model import Predictor
from trailkit.rl import evaluate_episode

CHECKPOINTS = Path('data/checkpoints')


def initialise(mode, first_seed, horizon=None):
    global cfg, predictor, models, seed
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cfg = config()
    if horizon is not None:
        cfg['rl']['episode_steps'] = horizon
    seed = first_seed
    predictor = None
    models = {'heuristic': None, 'PPO': PPO.load(CHECKPOINTS / 'policy.zip', device='cpu')}
    if mode == 'modified':
        cfg['drone'].update(size_m=[.75, .75, .22], response_s=.45, max_accel_mps2=1.2)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        size = (cfg['image']['width'], cfg['image']['height'])
        predictor = Predictor(CHECKPOINTS / 'segmentation.pt', device=device, size=size)
        models['adapted PPO'] = PPO.load(CHECKPOINTS / 'policy_adapted.zip', device='cpu')


def evaluate(task):
    method, episode = task
    row = evaluate_episode(cfg, models[method], episode, predictor, seed)
    return dict(row, method=method, seed=seed + episode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['nominal', 'modified'])
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--first-seed', type=int, default=7100)
    parser.add_argument('--horizon', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.workers < 1 or (args.horizon is not None and args.horizon < 1):
        parser.error('episodes, workers and horizon must be positive')

    methods = ['heuristic', 'PPO']
    if args.mode == 'modified':
        methods.append('adapted PPO')
    tasks = [(method, episode) for episode in range(args.episodes) for method in methods]
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=initialise,
                             initargs=(args.mode, args.first_seed, args.horizon)) as pool:
        for row in pool.map(evaluate, tasks):
            rows.append(row)
            if len(rows) % (5 * len(methods)) == 0 or len(rows) == len(tasks):
                print(f'{len(rows)}/{len(tasks)} completed', flush=True)

    summary = {}
    for method in methods:
        results = [row for row in rows if row['method'] == method]
        summary[method] = dict(
            episodes=len(results),
            successes=sum(row['success'] for row in results),
            collisions=sum(row['collision'] for row in results),
            endings=dict(Counter(row['end_reason'] for row in results)),
            mean_steps=mean(row['steps'] for row in results),
            mean_progress_m=mean(row['progress_m'] for row in results),
            mean_lateral_error_m=mean(row['mean_error_m'] for row in results),
            mean_return=mean(row['reward'] for row in results),
        )
    report = args.output or Path('data') / f'rl_evaluation_{args.mode}.json'
    horizon = args.horizon or config()['rl']['episode_steps']
    write_json(report, dict(mode=args.mode, horizon_steps=horizon, first_seed=args.first_seed,
                            summary=summary, episodes=rows))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
