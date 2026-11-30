
import numpy as np

# ==========================================
# MAZE DIMENSIONS
# ==========================================

COLS = 23
ROWS = 15

# Original 2D game measurements
CELL = 50
WALL_THICKNESS = 8

ORIGIN_X = 40
ORIGIN_Y = 95

# ==========================================
# 3D WORLD DIMENSIONS
# ==========================================

# One maze cell = one 3D world unit
WORLD_CELL_SIZE = 1.0

WORLD_WALL_THICKNESS = WALL_THICKNESS / CELL

# World coordinate convention:
# X = East
# Y = Up
# Z = South

# ==========================================
# START AND FINISH
# ==========================================

START_CELL = (0, ROWS // 2)
FINISH_CELL = (COLS - 1, ROWS // 2)

# ==========================================
# PLAYER
# ==========================================

BALL_RADIUS = 11
BALL_SPEED = 230

PLAYER_RADIUS_3D = BALL_RADIUS / CELL
PLAYER_SPEED_3D = BALL_SPEED / CELL

PLAYER_START_HEIGHT = PLAYER_RADIUS_3D


# ==========================================
# COORDINATE CONVERSIONS
# ==========================================

def cell_center_3d(col, row, height=0.0):
    """
    Convert a maze cell into its 3D world center.

    X = column
    Y = vertical height
    Z = row
    """

    return np.array([
        col + WORLD_CELL_SIZE / 2,
        height,
        row + WORLD_CELL_SIZE / 2
    ], dtype=float)


def old_screen_to_world(position_2d, height=PLAYER_START_HEIGHT):
    """
    Convert an absolute screen position from
    the original 2D game into 3D world coordinates.
    """

    old_x, old_y = position_2d

    return np.array([
        (old_x - ORIGIN_X) / CELL,
        height,
        (old_y - ORIGIN_Y) / CELL
    ], dtype=float)


def world_to_old_screen(position_3d):
    """
    Convert an X/Z world position back into
    the original 2D screen coordinate system.
    """

    x, _, z = position_3d

    return np.array([
        ORIGIN_X + x * CELL,
        ORIGIN_Y + z * CELL
    ], dtype=float)
