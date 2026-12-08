"""Why does the drone still hit things? For every collision episode, describe the obstacle that was hit:
where it was in the vehicle frame, how the vehicle was moving, and whether the depth map ever showed it."""
import argparse, json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def init(name, residual):
    global cfg, ctrl, cname
    import cv2, torch
    torch.set_num_threads(1); cv2.setNumThreads(1)
    from trailkit.core import config
    from eval_trail import make
    cfg = config(); cname = name; ctrl = make(name, cfg, residual)


def work(seed):
    from trailkit.env import TrailEnv
    from trailkit.core import yaw_rot
    from trailkit.follow import OCCUPIED
    from trailkit.memory import OccupancyMemory, ego_delta
    env = TrailEnv(cfg, seed_offset=2000000)
    obs, _ = env.reset(seed=seed); ctrl.reset()
    g = cfg['map']; n = g['size']
    xs = g['x_min'] + (np.arange(n) + .5) * (g['x_max'] - g['x_min']) / n
    ys = g['y_min'] + (np.arange(n) + .5) * (g['y_max'] - g['y_min']) / n
    mem = OccupancyMemory(cfg); pose = None; hist = []
    done = False
    while not done:
        p = (env.pos.copy(), float(env.yaw))
        m = mem.update(obs['map'][OCCUPIED] > .5, ego_delta(*pose, *p) if pose else None); pose = p
        a = ctrl(obs, env=env) if getattr(ctrl, 'uses_pose', False) else ctrl(obs)
        hist.append((p, obs['map'][OCCUPIED] > .5, m.copy() > .5, np.array(a), float(getattr(ctrl, 'scale', 1.))))
        obs, r, term, trunc, info = env.step(a); done = term or trunc
    if not info['collision']:
        return dict(seed=seed, collision=False, end='success' if info['success'] else 'other')
    s = env.scene; pos = env.pos; lo, hi = s._lo, s._hi
    if pos[2] - env.half <= s.ground(*pos[:2]):
        return dict(seed=seed, collision=True, kind='ground')
    band = (lo[:, 2] <= pos[2] + env.half) & (hi[:, 2] >= pos[2] - env.half)
    d = np.maximum(np.maximum(lo[:, :2] - pos[:2], pos[:2] - hi[:, :2]), 0); dist = np.where(band, np.linalg.norm(d, axis=1), 1e9)
    i = int(dist.argmin()); size = hi[i] - lo[i]
    kind = ('foliage' if s._cl[i] == 2 else 'branch' if size[2] < .2 else 'trail_block' if size[2] < 2.45 and size[0] > .55 else 'trunk')
    near = np.clip(pos[:2], lo[i, :2], hi[i, :2])                      # closest point of the box, world
    R = yaw_rot(env.yaw)[:2, :2]
    rel = R.T @ (near - pos[:2]); vb = R.T @ env.vel
    bearing = float(np.degrees(np.arctan2(rel[1], rel[0])))
    # was that point ever visible in the instantaneous map / still in memory, k steps before impact?
    def seen_at(k, use_mem):
        if k > len(hist): return None
        (pp, yy), occ, mm, a, sc = hist[-k]
        q = yaw_rot(yy)[:2, :2].T @ (near - pp[:2])
        grid = mm if use_mem else occ
        ii, jj = np.nonzero(grid)
        if not len(ii): return False
        return bool((np.hypot(xs[ii] - q[0], ys[jj] - q[1]) < .45).any())
    gp = getattr(ctrl, 'pts', None); (lp, ly) = hist[-1][0]; ql = yaw_rot(ly)[:2, :2].T @ (near - lp[:2])
    gate_gap = float(np.hypot(*(gp - ql).T).min()) if gp is not None and len(gp) else None
    first_seen = next((k for k in range(len(hist), 0, -1) if seen_at(k, False)), 0)
    return dict(seed=seed, collision=True, kind=kind, bearing_deg=bearing, speed=float(np.hypot(*vb)), vfwd=float(vb[0]), vlat=float(vb[1]),
                offtrail=float(abs(pos[1] - s.center(pos[0])) - s.width / 2), x=float(pos[0]), steps=len(hist),
                seen_now=seen_at(1, False), mem_now=seen_at(1, True), seen_5=seen_at(5, False), mem_5=seen_at(5, True),
                first_seen_steps_before=first_seen, last_cmd=[float(v) for v in hist[-1][3]], last_scale=hist[-1][4],
                scales=[round(h[4], 2) for h in hist[-8:]], gate_gap=gate_gap)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--controller', default='residual_safe'); ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--workers', type=int, default=22); ap.add_argument('--residual', default='data/checkpoints/residual_policy.zip'); ap.add_argument('--output')
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.controller, a.residual)) as pool:
        rows = list(pool.map(work, range(7100, 7100 + a.episodes)))
    col = [r for r in rows if r['collision']]
    print(a.controller, 'collisions', len(col), 'of', len(rows))
    print('kind', dict(Counter(r['kind'] for r in col)))
    c = [r for r in col if r['kind'] != 'ground']
    sector = lambda b: 'front(<30)' if abs(b) < 30 else 'front-side(30-60)' if abs(b) < 60 else 'side(60-120)' if abs(b) < 120 else 'rear'
    print('sector', dict(Counter(sector(r['bearing_deg']) for r in c)))
    print('seen in map at impact', sum(bool(r['seen_now']) for r in c), ' in memory at impact', sum(bool(r['mem_now']) for r in c),
          ' in memory 5 steps before', sum(bool(r['mem_5']) for r in c), ' never seen', sum(r['first_seen_steps_before'] == 0 for r in c))
    print('off trail edge at impact (m>0 = outside trail)', np.round([r['offtrail'] for r in c], 1).tolist())
    for r in c:
        print(f"{r['seed']} {r['kind']:11s} bearing {r['bearing_deg']:+5.0f} v=({r['vfwd']:+.2f},{r['vlat']:+.2f}) off {r['offtrail']:+.1f} "
              f"seen now/mem/mem5 {r['seen_now']}/{r['mem_now']}/{r['mem_5']} first {r['first_seen_steps_before']:3d} cmd {np.round(r['last_cmd'],2).tolist()} scales {r['scales']} gate_gap {r['gate_gap'] if r['gate_gap'] is None else round(r['gate_gap'],2)}")
    if a.output: Path(a.output).write_text(json.dumps(rows, indent=1))
