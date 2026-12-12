"""Render the README hero (assets/hero.gif, assets/hero.mp4) from the visualizer, offscreen.

Usage: python scripts/render_hero.py [--frames-dir DIR]
Needs numpy, numba, pygame and ffmpeg on PATH.
"""
import argparse
import os
import subprocess
import sys
import tempfile

os.environ.pop('XDG_SESSION_TYPE', None)
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pygame  # noqa: E402
import visualizer as V  # noqa: E402

W, H = 1280, 780
HOURS = 48
STRIDE = 3
HOLD = 40
FPS = 20


def render_frames(out):
    viz = V.Visualizer()
    viz.win_w, viz.win_h = W, H
    viz.screen = pygame.display.set_mode((W, H))
    viz.buffer = pygame.Surface((W, H))
    viz.text_scale = 'medium'
    viz._apply_text_scale()
    viz._generate(HOURS - 24)
    full = {k: v.copy() for k, v in viz.data.items()}
    n = len(full['bg'])
    viz.pixels_per_step = viz._chart_rect().width / n

    end = n - 1
    ts = list(range(12, end + 1, STRIDE))
    if ts[-1] != end:
        ts.append(end)
    steps = ts + [end] * HOLD
    for frame, t in enumerate(steps):
        viz.data = {k: v[:t] for k, v in full.items()}
        viz.total_steps = t
        viz.scroll_x = 0
        viz._render_scene()
        pygame.image.save(viz.buffer.convert(24), os.path.join(out, f'f{frame:04d}.png'))
    print(len(steps), 'frames', n, 'steps', 'seed', viz.seed)


def encode(frames, assets):
    src = ['-framerate', str(FPS), '-i', os.path.join(frames, 'f%04d.png')]
    palette = os.path.join(frames, 'palette.png')
    ff = ['ffmpeg', '-y', '-loglevel', 'error']
    subprocess.run(ff + src + ['-vf', 'palettegen=stats_mode=diff', palette], check=True)
    subprocess.run(ff + src + ['-i', palette, '-lavfi', 'paletteuse=dither=none:diff_mode=rectangle',
                               '-loop', '0', os.path.join(assets, 'hero.gif')], check=True)
    subprocess.run(ff + src + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '28',
                               '-movflags', '+faststart', os.path.join(assets, 'hero.mp4')], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames-dir')
    args = ap.parse_args()
    assets = os.path.join(ROOT, 'assets')
    with tempfile.TemporaryDirectory() as tmp:
        frames = args.frames_dir or tmp
        os.makedirs(frames, exist_ok=True)
        render_frames(frames)
        encode(frames, assets)


if __name__ == '__main__':
    main()
