import math
import numpy as np

from config import (
    PLAYER_RADIUS_3D,
    PLAYER_SPEED_3D,
    PLAYER_START_HEIGHT,
    START_CELL,
    WORLD_WALL_THICKNESS,
    cell_center_3d
)


# ==========================================
# PLAYER INITIALIZATION
# ==========================================

def create_player_position():
    """
    Return the player's initial 3D world position.

    The player starts at the center of START_CELL.
    Its Y coordinate is the sphere center height.
    """

    return cell_center_3d(
        *START_CELL,
        height=PLAYER_START_HEIGHT
    )


# ==========================================
# MOVEMENT INPUT
# ==========================================

def movement_direction(keys, pygame_module, camera_yaw=0.0):
    """
    Convert WASD / arrow-key input into a normalized ground-plane
    direction relative to the camera's current horizontal orientation.

    Screen-relative controls:
        Up / W     = camera-forward (toward the top of the view)
        Down / S   = camera-backward (toward the bottom of the view)
        Right / D  = camera-right
        Left / A   = camera-left

    The camera orbits around the maze using the same yaw convention as
    calculate_camera_position() in maze_preview.py. Consequently, rotating
    the camera also rotates the player's movement basis, without changing
    the controls or the maze's world coordinates.

    Diagonal movement is normalized so it is not faster than horizontal
    or vertical movement.
    """

    pressed_right = keys[pygame_module.K_d] or keys[pygame_module.K_RIGHT]
    pressed_left = keys[pygame_module.K_a] or keys[pygame_module.K_LEFT]
    pressed_down = keys[pygame_module.K_s] or keys[pygame_module.K_DOWN]
    pressed_up = keys[pygame_module.K_w] or keys[pygame_module.K_UP]

    # Input on the screen-aligned axes: positive X is right, positive Y
    # is forward/up. The resulting world direction is built below.
    screen_right = float(bool(pressed_right)) - float(bool(pressed_left))
    screen_forward = float(bool(pressed_up)) - float(bool(pressed_down))

    # Match the camera orbit convention:
    # camera position = (sin(yaw) * distance, height, -cos(yaw) * distance)
    # At yaw=0 the camera looks along +Z and its screen-right axis is +X.
    sin_yaw = math.sin(float(camera_yaw))
    cos_yaw = math.cos(float(camera_yaw))

    camera_right = np.array([cos_yaw, 0.0, sin_yaw], dtype=float)
    camera_forward = np.array([-sin_yaw, 0.0, cos_yaw], dtype=float)

    direction = (
        screen_right * camera_right
        + screen_forward * camera_forward
    )

    length = np.linalg.norm(direction)
    if length > 1e-10:
        direction /= length

    return direction


# ==========================================
# CIRCLE-VERSUS-WALL COLLISION
# ==========================================

def circle_hits_wall(position, radius, wall_boxes):
    """
    Check whether a circular player footprint
    intersects any wall's rectangular X/Z footprint.

    Each wall box is represented by:
        {
            "center": NumPy 3D position,
            "size": NumPy dimensions
        }

    The vertical Y coordinate is deliberately ignored
    in M8. Height-aware collisions are introduced in M9.
    """

    px = float(position[0])
    pz = float(position[2])

    radius_squared = radius * radius

    for wall in wall_boxes:

        center = wall["center"]
        size = wall["size"]

        half_x = size[0] / 2
        half_z = size[2] / 2

        min_x = center[0] - half_x
        max_x = center[0] + half_x

        min_z = center[2] - half_z
        max_z = center[2] + half_z

        # Find the closest point on the wall rectangle.
        closest_x = max(min_x, min(px, max_x))
        closest_z = max(min_z, min(pz, max_z))

        dx = px - closest_x
        dz = pz - closest_z

        distance_squared = dx * dx + dz * dz

        # A tiny tolerance allows the player to slide
        # along a wall while remaining exactly tangent.
        if distance_squared < radius_squared - 1e-12:
            return True

    return False


# ==========================================
# PLAYER MOVEMENT
# ==========================================

def move_player(
    position,
    direction,
    dt,
    wall_boxes,
    radius=PLAYER_RADIUS_3D,
    speed=PLAYER_SPEED_3D,
    max_step=None
):
    """
    Move the player through the maze.

    Movement is:
        - frame-rate independent,
        - normalized,
        - divided into small substeps,
        - resolved independently along X and Z.

    Separate axis resolution allows the player to slide
    along walls instead of becoming completely stuck.

    The original position is not modified.
    A new NumPy position array is returned.
    """

    position = np.asarray(position, dtype=float)
    direction = np.asarray(direction, dtype=float)

    if position.shape != (3,):
        raise ValueError("Player position must contain 3 coordinates.")

    if direction.shape != (3,):
        raise ValueError("Movement direction must contain 3 coordinates.")

    if dt < 0:
        raise ValueError("Delta time cannot be negative.")

    if radius <= 0:
        raise ValueError("Player radius must be positive.")

    if speed < 0:
        raise ValueError("Movement speed cannot be negative.")

    # Work with a copy so callers keep their original array.
    new_position = position.copy()

    # Movement is restricted to the horizontal ground plane.
    direction = direction.copy()
    direction[1] = 0.0

    direction_length = np.linalg.norm(direction)

    if direction_length < 1e-10 or dt == 0 or speed == 0:
        return new_position

    # Normalize again to protect against accidental
    # non-normalized input from other parts of the game.
    direction /= direction_length

    movement = direction * speed * dt

    # Keep each movement substep small compared with
    # the wall thickness to prevent tunneling.
    if max_step is None:
        max_step = WORLD_WALL_THICKNESS / 2

    if max_step <= 0:
        raise ValueError("Maximum movement step must be positive.")

    largest_axis_movement = max(
        abs(movement[0]),
        abs(movement[2])
    )

    steps = max(
        1,
        math.ceil(largest_axis_movement / max_step)
    )

    step_x = movement[0] / steps
    step_z = movement[2] / steps

    # Resolve each small movement independently.
    for _ in range(steps):

        # --------------------------------------
        # X AXIS
        # --------------------------------------

        candidate = new_position.copy()
        candidate[0] += step_x

        if not circle_hits_wall(
            candidate,
            radius,
            wall_boxes
        ):
            new_position[0] = candidate[0]

        # --------------------------------------
        # Z AXIS
        # --------------------------------------

        candidate = new_position.copy()
        candidate[2] += step_z

        if not circle_hits_wall(
            candidate,
            radius,
            wall_boxes
        ):
            new_position[2] = candidate[2]

    return new_position