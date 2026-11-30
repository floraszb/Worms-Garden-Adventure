"""Reproducible M11 software-renderer benchmark.

Run from the project root, for example:
    python benchmark_m11.py FAST
    python benchmark_m11.py BALANCED

The maze seed, camera, window aspect ratio, and scene stay fixed.
One warm-up render is excluded; the reported value is the average
of several measured render-only samples.
"""

import argparse
import csv
import os
import statistics
import time

import numpy as np

from game.state import GameSession
from graphics.maze_renderer import render_maze


QUALITY_HEIGHTS = {
    "FAST": 300,
    "BALANCED": 420,
    "HIGH": 700,
    "NATIVE": None,
}


def render_dimensions(window_width, window_height, mode):
    if window_width <= 0 or window_height <= 0:
        raise ValueError("Window dimensions must be positive")
    if mode not in QUALITY_HEIGHTS:
        raise ValueError(f"Unknown quality mode: {mode}")

    preset_height = QUALITY_HEIGHTS[mode]
    height = window_height if preset_height is None else preset_height
    height = min(1200, max(160, int(height)))
    width = max(1, round(window_width * height / window_height))
    return int(width), int(height)


def main():
    parser = argparse.ArgumentParser(description="Measure M11 renderer performance")
    parser.add_argument("mode", choices=tuple(QUALITY_HEIGHTS), help="Quality mode to measure")
    parser.add_argument("--samples", type=int, default=3, help="Measured renders after warm-up (default: 3)")
    parser.add_argument("--window-width", type=int, default=1100)
    parser.add_argument("--window-height", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="m11_performance.csv")
    args = parser.parse_args()

    if args.samples < 2:
        parser.error("--samples must be at least 2")

    width, height = render_dimensions(
        args.window_width,
        args.window_height,
        args.mode,
    )

    session = GameSession(seed=args.seed)
    maze = session.maze
    target = np.array(
        [len(maze[0]) / 2.0, 0.0, len(maze) / 2.0],
        dtype=float,
    )
    eye = target + np.array([0.0, 16.0, -23.0], dtype=float)

    # The current renderer emits two floor triangles and twelve
    # triangles for each six-faced rectangular wall box.
    triangle_count = 2 + 12 * len(session.wall_boxes)

    common = dict(
        width=width,
        height=height,
        camera_position=eye,
        target=target,
        focal_length=420.0,
        projection="perspective",
        ortho_scale=13.0,
    )

    print(f"Mode: {args.mode}")
    print(f"Fixed maze: {len(maze[0])}x{len(maze)} (seed {args.seed})")
    print(f"Window aspect: {args.window_width}:{args.window_height}")
    print(f"Framebuffer: {width}x{height} ({width * height:,} pixels)")
    print(f"Submitted triangles (calculated from scene geometry): {triangle_count:,}")
    print("Performing one warm-up render...")
    render_maze(maze, **common)

    timings_ms = []
    for index in range(args.samples):
        start = time.perf_counter()
        render_maze(maze, **common)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings_ms.append(elapsed_ms)
        print(f"Sample {index + 1}/{args.samples}: {elapsed_ms:.2f} ms")

    average_ms = statistics.mean(timings_ms)
    median_ms = statistics.median(timings_ms)
    pixel_count = width * height

    print("\nRESULT")
    print(f"Average render time: {average_ms:.2f} ms")
    print(f"Median render time:  {median_ms:.2f} ms")
    print(f"Render-only upper-bound rate: {1000.0 / average_ms:.2f} renders/s")
    print("Note: this is render-only time, not measured total game FPS.")

    file_exists = os.path.exists(args.output)
    with open(args.output, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow([
                "mode", "window_width", "window_height", "framebuffer_width",
                "framebuffer_height", "pixels", "triangles", "samples",
                "average_render_ms", "median_render_ms", "maze_seed",
            ])
        writer.writerow([
            args.mode,
            args.window_width,
            args.window_height,
            width,
            height,
            pixel_count,
            triangle_count,
            args.samples,
            f"{average_ms:.2f}",
            f"{median_ms:.2f}",
            args.seed,
        ])

    print(f"\nAppended result to: {args.output}")


if __name__ == "__main__":
    main()
