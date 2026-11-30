import math
import numpy as np

NEAR_PLANE = 0.1


def normalize(vector):
    """Return a unit-length copy of a vector."""
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)

    if length < 1e-9:
        raise ValueError("Cannot normalize a zero-length vector.")

    return vector / length


def camera_basis(eye, target, world_up=None):
    """
    Calculate the camera's forward, right, and up directions.

    The camera looks from eye towards target.
    """
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)

    if world_up is None:
        world_up = np.array([0.0, 1.0, 0.0])

    world_up = normalize(world_up)

    forward = normalize(target - eye)

    # A true overhead camera points almost parallel to the usual world-up
    # axis.  In that case the cross product would be zero (or numerically
    # unstable), so use world +Z as the screen-up reference.  This makes an
    # overhead view align with the game's yaw=0 movement basis: +X is right
    # and +Z is toward the top of the screen.
    if abs(float(np.dot(world_up, forward))) > 0.999:
        world_up = np.array([0.0, 0.0, 1.0], dtype=float)
        if abs(float(np.dot(world_up, forward))) > 0.999:
            world_up = np.array([1.0, 0.0, 0.0], dtype=float)

    right = normalize(np.cross(world_up, forward))
    up = normalize(np.cross(forward, right))

    return right, up, forward


def world_to_camera(point, eye, target=None, basis=None):
    """
    Convert a point from world coordinates to camera coordinates.

    Returns:
        [camera_x, camera_y, depth]
    """
    point = np.asarray(point, dtype=float)
    eye = np.asarray(eye, dtype=float)

    if basis is None:
        right, up, forward = camera_basis(eye, target)
    else:
        right, up, forward = basis

    direction = point - eye

    camera_x = np.dot(direction, right)
    camera_y = np.dot(direction, up)
    depth = np.dot(direction, forward)

    return np.array([camera_x, camera_y, depth])


def perspective_project(
    camera_point,
    width,
    height,
    fov_y_deg=65.0,
    near=NEAR_PLANE
):
    """
    Project a camera-space point using perspective projection.

    Returns None if the point is behind or too close to the camera.
    """
    x, y, depth = camera_point

    if depth <= near:
        return None

    focal_length = (height / 2) / math.tan(
        math.radians(fov_y_deg) / 2
    )

    screen_x = width / 2 + focal_length * x / depth
    screen_y = height / 2 - focal_length * y / depth

    return screen_x, screen_y, depth


def orthographic_project(
    camera_point,
    width,
    height,
    pixels_per_unit=140.0,
    near=NEAR_PLANE
):
    """
    Project a camera-space point using orthographic projection.

    Object size does not change with depth.
    """
    x, y, depth = camera_point

    if depth <= near:
        return None

    screen_x = width / 2 + pixels_per_unit * x
    screen_y = height / 2 - pixels_per_unit * y

    return screen_x, screen_y, depth


def clip_line_near(start, end, near=NEAR_PLANE):
    """
    Clip a 3D line segment against the camera's near plane.

    Both inputs are camera-space points.
    Returns None if the entire line is behind the near plane.
    """
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    start_visible = start[2] >= near
    end_visible = end[2] >= near

    if not start_visible and not end_visible:
        return None

    if start_visible and end_visible:
        return start, end

    # One endpoint is visible and the other is behind.
    t = (near - start[2]) / (end[2] - start[2])
    intersection = start + t * (end - start)

    if start_visible:
        return start, intersection

    return intersection, end