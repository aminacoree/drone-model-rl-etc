"""Replay a saved controller on a simulator seed and export a GIF and telemetry."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import evaluate_policies as evaluator
from trailkit.rl import evaluate_episode

BG = '#131d29'
TEXT = '#eef3f9'
MUTED = '#a8bacd'
RED = '#ff796e'
FONT = ImageFont.load_default(size=16)
TITLE = ImageFont.load_default(size=23)


class Recorder:
    def __init__(self, cfg, keep_frames=True):
        self.keep_frames = keep_frames
        self.rows = []
        self.frames = []
        grid = cfg['map']
        n = grid['size']
        self.xs = np.linspace(grid['x_min'], grid['x_max'], n, endpoint=False)
        self.ys = np.linspace(grid['y_min'], grid['y_max'], n, endpoint=False)
        self.xs += (grid['x_max'] - grid['x_min']) / (2*n)
        self.ys += (grid['y_max'] - grid['y_min']) / (2*n)

    def __call__(self, env, obs, action, reward, total):
        self.scene = env.scene
        self.radius = float(env.radius)
        trail, occupancy, _, _, observed, _ = obs['map']
        ahead = (self.xs[:, None] > 0) & (self.xs[:, None] < 1.5) & (abs(self.ys[None, :]) < env.radius)
        command = [None, None, None] if action is None else np.clip(action, -1, 1).tolist()
        self.rows.append(dict(
            step=env.steps, time_s=round(env.steps*env.d['dt_s'], 3),
            x_m=float(env.pos[0]), y_m=float(env.pos[1]), z_m=float(env.pos[2]), yaw_rad=float(env.yaw),
            forward=command[0], lateral=command[1], yaw=command[2], reward=reward, return_so_far=total,
            occupied_ahead=int(np.count_nonzero(ahead & (occupancy > .5))),
            observed_ahead=int(np.count_nonzero(ahead & (observed > .5)))))
        if self.keep_frames:
            self.frames.append((env.captured_rgb.copy(), trail, occupancy, observed))


def route_layer(recorder, reference, position_z):
    size = (663, 251)
    result = Image.new('RGB', size, '#192737')
    draw = ImageDraw.Draw(result)
    world_y = [row['y_m'] for row in recorder.rows + reference.rows]
    lo_y = min(-5, min(world_y) - 0.5)
    hi_y = max(5, max(world_y) + 0.5)
    sx = (size[0] - 28) / 34
    sy = (size[1] - 32) / (hi_y - lo_y)

    def point(x, y):
        return (14 + (x + 4) * sx, size[1] - 18 - (y - lo_y) * sy)

    xs = np.linspace(-4, 30, 160)
    center = recorder.scene.center(xs)
    half = recorder.scene.width / 2
    strip = [point(x, y - half) for x, y in zip(xs, center)]
    strip += [point(x, y + half) for x, y in zip(xs[::-1], center[::-1])]
    draw.polygon(strip, fill='#354242')
    draw.line([point(x, y) for x, y in zip(xs, center)], fill='#9cae93', width=1)
    for lo, hi, _ in recorder.scene.boxes:
        if hi[0] < -4 or lo[0] > 30 or hi[1] < lo_y or lo[1] > hi_y:
            continue
        fill = '#af745b' if lo[2] <= position_z <= hi[2] else '#344157'
        draw.rectangle((*point(lo[0], hi[1]), *point(hi[0], lo[1])), fill=fill)
    draw.line([point(28, lo_y), point(28, hi_y)], fill='#d3bd78', width=2)
    draw.text(point(27, lo_y), 'goal', font=FONT, fill=TEXT)
    if reference is not recorder:
        draw.line([point(row['x_m'], row['y_m']) for row in reference.rows], fill='#76b7fa', width=2)
    return result, point, sx, sy


def make_frame(recorder, reference, index, label, ending, terminal, speed):
    row = recorder.rows[index]
    rgb, trail, occupancy, observed = recorder.frames[index]
    canvas = Image.new('RGB', (968, 590), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 11), label, font=TITLE, fill=TEXT)
    status = ending.upper() if terminal else 'RUNNING'
    draw.text((720, 15), f'{row["time_s"]:05.1f} s   {status}', font=FONT, fill=RED if terminal else MUTED)
    draw.text((720, 38), f'{speed:g}x playback', font=FONT, fill=MUTED)
    for key, name, x in [('front', 'Front RGB', 16), ('bottom', 'Downward RGB', 250)]:
        draw.text((x, 55), name, font=FONT, fill=TEXT)
        canvas.paste(Image.fromarray(rgb[key]).resize((216, 144), Image.Resampling.NEAREST), (x, 81))

    local = np.zeros((*trail.shape, 3), np.uint8)
    local[:] = (35, 48, 63)
    local[observed > .5] = (51, 84, 109)
    local[trail > .3] = (92, 164, 117)
    local[occupancy > .5] = (224, 98, 87)
    map_picture = Image.fromarray(local[::-1].copy()).resize((144, 144), Image.Resampling.NEAREST)
    draw.text((484, 55), 'Local map', font=FONT, fill=TEXT)
    canvas.paste(map_picture, (484, 81))
    ix = int(np.searchsorted(recorder.xs, 0))
    iy = int(np.searchsorted(recorder.ys, 0))
    px, py = 484 + (iy + .5) * 144 / len(recorder.ys), 81 + (len(recorder.xs) - ix - .5) * 144 / len(recorder.xs)
    draw.ellipse((px-3, py-3, px+3, py+3), fill='white')
    draw.text((641, 84), 'Forward is up', font=FONT, fill=MUTED)
    for i, (name, color) in enumerate([('Trail evidence', '#5ca475'), ('Occupied', '#e06257'),
                                        ('Observed', '#33546d'), ('Unknown', '#23303f')]):
        y = 113 + i*24
        draw.rectangle((642, y+4, 653, y+15), fill=color)
        draw.text((661, y), name, font=FONT, fill=TEXT)

    draw.text((16, 252), 'World view  ·  simulator ground truth', font=FONT, fill=TEXT)
    legend = 'Yellow: replay path'
    if reference is not recorder:
        legend += '   Blue: same-seed heuristic'
    if ending == 'collision':
        legend += '   Red circle: collision'
    draw.text((16, 546), legend, font=FONT, fill=MUTED)
    top, point, sx, sy = route_layer(recorder, reference, row['z_m'])
    dw = ImageDraw.Draw(top)
    dw.line([point(s['x_m'], s['y_m']) for s in recorder.rows[:index+1]], fill='#ffe090', width=3)
    x, y = point(row['x_m'], row['y_m'])
    rx, ry = recorder.radius*sx, recorder.radius*sy
    dw.ellipse((x-rx, y-ry, x+rx, y+ry), outline=RED if terminal and ending == 'collision' else '#ffe090', width=3)
    dw.line([(x, y), point(row['x_m'] + .9*np.cos(row['yaw_rad']), row['y_m'] + .9*np.sin(row['yaw_rad']))],
            fill=TEXT, width=2)
    canvas.paste(top, (16, 277))

    draw.text((705, 253), 'Latest normalized command', font=FONT, fill=TEXT)
    for i, name in enumerate(('forward', 'lateral', 'yaw')):
        val = row[name]
        value = '—' if val is None else f'{val:+.2f}'
        draw.text((705, 285 + i*27), f'{name.capitalize():11} {value}', font=FONT, fill=TEXT)
    draw.text((705, 387), f'X progress   {row["x_m"]:.2f} m', font=FONT, fill=TEXT)
    draw.text((705, 416), f'Return         {row["return_so_far"]:+.1f}', font=FONT, fill=TEXT)
    draw.text((705, 445), f'Occupied ahead    {row["occupied_ahead"]}', font=FONT, fill=TEXT)
    draw.text((705, 474), f'Observed ahead    {row["observed_ahead"]}', font=FONT, fill=TEXT)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['nominal', 'modified'])
    parser.add_argument('method', choices=['heuristic', 'PPO', 'adapted PPO'])
    parser.add_argument('seed', type=int)
    parser.add_argument('--horizon', type=int, default=480)
    args = parser.parse_args()
    evaluator.initialise(args.mode, args.seed, args.horizon)
    if args.method not in evaluator.models:
        parser.error(f'{args.method} is unavailable for {args.mode}')
    cfg, predictor = evaluator.cfg, evaluator.predictor
    recorder = Recorder(cfg)
    summary = evaluate_episode(cfg, evaluator.models[args.method], predictor=predictor,
                               first_seed=args.seed, observer=recorder)
    if args.method == 'heuristic':
        reference = recorder
    else:
        reference = Recorder(cfg, keep_frames=False)
        evaluate_episode(cfg, predictor=predictor, first_seed=args.seed, observer=reference)
    ending = summary['end_reason']
    folder = Path('data/replays')
    folder.mkdir(parents=True, exist_ok=True)
    key = f'{args.mode}_{args.method.lower().replace(" ", "_")}_{args.seed}'
    last = len(recorder.rows) - 1
    stride = 3 if last > 200 else 2
    duration = 100 if stride == 3 else 150
    speed = round(cfg['drone']['dt_s']*stride*1000/duration, 2)
    frames = [make_frame(recorder, reference, i, f'{args.mode.title()}  /  {args.method}  /  seed {args.seed}',
                         ending, i == last, speed) for i in [*range(0, last, stride), last]]
    frames[0].save(folder / f'{key}.gif', save_all=True, append_images=frames[1:],
                   duration=[duration]*(len(frames)-1) + [1500], loop=0, optimize=True)
    with (folder / f'{key}.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=recorder.rows[0].keys())
        writer.writeheader()
        writer.writerows(recorder.rows)
    print(key, summary, flush=True)


if __name__ == '__main__':
    main()
