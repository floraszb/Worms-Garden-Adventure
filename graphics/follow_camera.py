"""Helpers for a cached, scrolling top-down follow-camera view."""

import math

import numpy as np

from graphics.maze_renderer import render_maze

FOLLOW_PIXELS_PER_UNIT = 30.0
FOLLOW_MAP_MARGIN = 8.0
FOLLOW_CAMERA_HEIGHT = 24.0


def follow_map_dimensions(cols, rows, pixels_per_unit=FOLLOW_PIXELS_PER_UNIT,
                          margin=FOLLOW_MAP_MARGIN):
    """Return a map framebuffer large enough for the maze and garden rim."""
    if cols <= 0 or rows <= 0:
        raise ValueError("Maze dimensions must be positive.")
    if pixels_per_unit <= 0 or margin < 0:
        raise ValueError("Scale must be positive and margin non-negative.")
    return (
        int(math.ceil((cols + 2.0 * margin) * pixels_per_unit)),
        int(math.ceil((rows + 2.0 * margin) * pixels_per_unit)),
    )


def build_follow_map(maze, pixels_per_unit=FOLLOW_PIXELS_PER_UNIT):
    """Render the static maze and outer garden once from directly above."""
    rows = len(maze)
    cols = len(maze[0])
    width, height = follow_map_dimensions(cols, rows, pixels_per_unit)
    map_target = np.array([cols / 2.0, 0.0, rows / 2.0], dtype=float)
    map_eye = map_target + np.array([0.0, FOLLOW_CAMERA_HEIGHT, 0.0])
    image, depth = render_maze(
        maze,
        width=width,
        height=height,
        camera_position=map_eye,
        target=map_target,
        focal_length=pixels_per_unit,
        projection="orthographic",
        ortho_scale=pixels_per_unit,
    )
    return image, depth, map_target


def crop_follow_view(map_image, map_depth, map_target, player_position,
                     view_width, view_height,
                     pixels_per_unit=FOLLOW_PIXELS_PER_UNIT):
    """Crop a player-centered viewport from the static top-down world cache.

    The crop is clamped at the garden bounds.  The returned target is the
    exact world coordinate at the center of the crop, suitable for rendering
    moving 3D objects and particles into the cropped color/depth buffers.
    """
    if map_image.ndim != 3 or map_image.shape[2] != 3:
        raise ValueError("Map image must be an HxWx3 RGB array.")
    if map_depth.shape != map_image.shape[:2]:
        raise ValueError("Map depth dimensions must match the map image.")
    if view_width <= 0 or view_height <= 0:
        raise ValueError("Viewport dimensions must be positive.")

    map_height, map_width = map_image.shape[:2]
    view_width = min(int(view_width), map_width)
    view_height = min(int(view_height), map_height)
    map_target = np.asarray(map_target, dtype=float)
    player_position = np.asarray(player_position, dtype=float)

    player_x = map_width * 0.5 + (player_position[0] - map_target[0]) * pixels_per_unit
    player_y = map_height * 0.5 - (player_position[2] - map_target[2]) * pixels_per_unit
    left = int(round(player_x - view_width * 0.5))
    top = int(round(player_y - view_height * 0.5))
    left = max(0, min(map_width - view_width, left))
    top = max(0, min(map_height - view_height, top))
    right = left + view_width
    bottom = top + view_height

    center_x = map_target[0] + (left + view_width * 0.5 - map_width * 0.5) / pixels_per_unit
    center_z = map_target[2] - (top + view_height * 0.5 - map_height * 0.5) / pixels_per_unit
    view_target = np.array([center_x, 0.0, center_z], dtype=float)

    return (
        map_image[top:bottom, left:right].copy(),
        map_depth[top:bottom, left:right].copy(),
        view_target,
        (left, top),
    )
