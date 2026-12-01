"""Small, testable helpers for the worm's-eye first-person camera."""

import math

import numpy as np


FIRST_PERSON_EYE_HEIGHT = 0.18
FIRST_PERSON_LOOK_DISTANCE = 2.2
FIRST_PERSON_FOV_DEGREES = 72.0
FIRST_PERSON_LOOK_DOWN = 0.30
VIEW_MODES = ("GARDEN", "FOLLOW", "FIRST_PERSON")


def next_view_mode(current_mode):
    """Cycle Garden -> Follow -> First Person -> Garden."""
    if current_mode not in VIEW_MODES:
        raise ValueError(f"Unknown camera view mode: {current_mode}")
    return VIEW_MODES[(VIEW_MODES.index(current_mode) + 1) % len(VIEW_MODES)]


def heading_from_yaw(yaw):
    """Convert the movement/camera yaw convention into a horizontal heading."""
    angle = float(yaw)
    return np.array([-math.sin(angle), 0.0, math.cos(angle)], dtype=float)


def yaw_from_heading(heading):
    """Return the camera yaw that faces along a horizontal heading vector."""
    vector = np.asarray(heading, dtype=float)
    if vector.shape != (3,):
        raise ValueError("Heading must contain exactly three coordinates.")
    horizontal = np.array([vector[0], 0.0, vector[2]], dtype=float)
    length = float(np.linalg.norm(horizontal))
    if length < 1e-10:
        raise ValueError("Heading must have a non-zero horizontal component.")
    horizontal /= length
    return math.atan2(-float(horizontal[0]), float(horizontal[2]))


def first_person_camera_pose(
    player_position,
    player_heading,
    eye_height=FIRST_PERSON_EYE_HEIGHT,
    look_distance=FIRST_PERSON_LOOK_DISTANCE,
    look_down=0.0,
):
    """Return an eye-level camera pose that follows and faces with the worm.

    ``look_down`` lowers the target point relative to the eye. A small value
    makes ground hazards visible in first-person without making the view feel
    like a steep overhead camera.
    """
    position = np.asarray(player_position, dtype=float)
    heading = np.asarray(player_heading, dtype=float)
    if position.shape != (3,) or heading.shape != (3,):
        raise ValueError("Player position and heading must each contain 3 coordinates.")
    if eye_height < 0 or look_distance <= 0 or look_down < 0:
        raise ValueError(
            "Eye height and look-down must be non-negative, and look distance positive."
        )

    horizontal = np.array([heading[0], 0.0, heading[2]], dtype=float)
    length = float(np.linalg.norm(horizontal))
    if length < 1e-10:
        raise ValueError("Player heading must have a non-zero horizontal component.")
    horizontal /= length

    eye = position.copy()
    eye[1] += float(eye_height)
    target = eye + horizontal * float(look_distance)
    target[1] -= float(look_down)
    return eye, target


def first_person_focal_length(framebuffer_height, fov_degrees=FIRST_PERSON_FOV_DEGREES):
    """Convert a vertical field of view into the renderer's pixel focal length."""
    height = int(framebuffer_height)
    fov = float(fov_degrees)
    if height <= 0:
        raise ValueError("Framebuffer height must be positive.")
    if not 1.0 < fov < 179.0:
        raise ValueError("Field of view must be between 1 and 179 degrees.")
    return (height * 0.5) / math.tan(math.radians(fov) * 0.5)


def heading_to_open_passage(maze, player_position, preferred_heading):
    """Choose the open cell passage most closely aligned with a heading.

    This is especially useful when entering first-person at the spawn cell:
    the initial orientation should look into the maze, not into a closed wall.
    """
    position = np.asarray(player_position, dtype=float)
    preferred = np.asarray(preferred_heading, dtype=float)
    if position.shape != (3,) or preferred.shape != (3,):
        raise ValueError("Position and preferred heading must each have 3 coordinates.")
    if not maze or not maze[0]:
        raise ValueError("Maze must contain at least one row and one column.")

    rows = len(maze)
    cols = len(maze[0])
    col = max(0, min(cols - 1, int(math.floor(float(position[0])))))
    row = max(0, min(rows - 1, int(math.floor(float(position[2])))))

    preferred_horizontal = np.array([preferred[0], 0.0, preferred[2]], dtype=float)
    length = float(np.linalg.norm(preferred_horizontal))
    if length < 1e-10:
        preferred_horizontal = np.array([1.0, 0.0, 0.0])
    else:
        preferred_horizontal /= length

    direction_vectors = {
        "N": np.array([0.0, 0.0, -1.0]),
        "E": np.array([1.0, 0.0, 0.0]),
        "S": np.array([0.0, 0.0, 1.0]),
        "W": np.array([-1.0, 0.0, 0.0]),
    }
    walls = maze[row][col]["walls"]
    open_directions = [
        direction_vectors[name]
        for name in ("N", "E", "S", "W")
        if not walls[name]
    ]
    if not open_directions:
        return preferred_horizontal

    return max(
        open_directions,
        key=lambda direction: float(np.dot(direction, preferred_horizontal)),
    ).copy()
