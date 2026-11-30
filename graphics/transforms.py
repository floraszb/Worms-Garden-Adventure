
import numpy as np


# --------------------------------------------------
# VECTOR UTILITIES
# --------------------------------------------------

def vector_length(vector):
    """Return the length (magnitude) of a vector."""
    vector = np.asarray(vector, dtype=float)
    return np.linalg.norm(vector)


def normalize(vector):
    """Return a unit vector with the same direction."""
    vector = np.asarray(vector, dtype=float)

    length = vector_length(vector)

    if length == 0:
        raise ValueError("Cannot normalize a zero-length vector.")

    return vector / length


def dot_product(a, b):
    """Measure how strongly two vectors point in the same direction."""
    return np.dot(a, b)


def cross_product(a, b):
    """Return a vector perpendicular to both input vectors."""
    return np.cross(a, b)


# --------------------------------------------------
# 4x4 TRANSFORMATION MATRICES
# --------------------------------------------------

def translation(tx, ty, tz):
    """Create a matrix that moves an object."""
    matrix = np.eye(4)

    matrix[:3, 3] = [tx, ty, tz]

    return matrix


def rotation_x(angle_rad):
    """Rotate around the X axis."""
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)

    return np.array([
        [1, 0,  0, 0],
        [0, c, -s, 0],
        [0, s,  c, 0],
        [0, 0,  0, 1]
    ], dtype=float)


def rotation_y(angle_rad):
    """Rotate around the Y axis."""
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)

    return np.array([
        [ c, 0, s, 0],
        [ 0, 1, 0, 0],
        [-s, 0, c, 0],
        [ 0, 0, 0, 1]
    ], dtype=float)


def rotation_z(angle_rad):
    """Rotate around the Z axis."""
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)

    return np.array([
        [c, -s, 0, 0],
        [s,  c, 0, 0],
        [0,  0, 1, 0],
        [0,  0, 0, 1]
    ], dtype=float)


def scale(sx, sy, sz):
    """Create a matrix that changes an object's dimensions."""
    return np.diag([sx, sy, sz, 1.0])


# --------------------------------------------------
# APPLYING TRANSFORMATIONS
# --------------------------------------------------

def transform_point(matrix, xyz):
    """
    Transform a position.

    The fourth component is 1, so translation affects it.
    """
    point = np.append(np.asarray(xyz, dtype=float), 1.0)

    transformed = matrix @ point

    return transformed[:3]


def transform_direction(matrix, xyz):
    """
    Transform a direction.

    The fourth component is 0, so translation does not affect it.
    """
    direction = np.append(np.asarray(xyz, dtype=float), 0.0)

    transformed = matrix @ direction

    return transformed[:3]


def transform_normal(matrix, normal):
    """
    Transform a surface normal correctly.

    Uses the inverse transpose of the upper-left 3x3 matrix.
    """
    normal_matrix = np.linalg.inv(matrix[:3, :3]).T

    transformed = normal_matrix @ np.asarray(normal, dtype=float)

    return normalize(transformed)


# --------------------------------------------------
# COMBINING TRANSFORMATIONS
# --------------------------------------------------

def compose_transform(position, rotation, object_scale):
    """
    Build a model matrix.

    Operations are applied in this order:
    1. Scale
    2. Rotate
    3. Translate
    """
    tx, ty, tz = position
    rx, ry, rz = rotation
    sx, sy, sz = object_scale

    T = translation(tx, ty, tz)

    Rx = rotation_x(rx)
    Ry = rotation_y(ry)
    Rz = rotation_z(rz)

    S = scale(sx, sy, sz)

    return T @ Rz @ Ry @ Rx @ S
