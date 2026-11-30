
import numpy as np


AMBIENT_STRENGTH = 0.25
DIFFUSE_STRENGTH = 0.75


def normalize(vector):
    """Return a unit-length copy of a vector."""

    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)

    if length < 1e-10:
        raise ValueError("Cannot normalize a zero-length vector")

    return vector / length


def calculate_face_normal(a, b, c):
    """
    Calculate the normalized normal vector of a triangle.

    The normal is perpendicular to the triangle's surface.
    """

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)

    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal)

    if length < 1e-10:
        return np.zeros(3)

    return normal / length


def calculate_lighting(normal, light_direction):
    """
    Calculate ambient + diffuse light intensity.

    light_direction points FROM the surface TOWARD the light.
    """

    normal = normalize(normal)
    light_direction = normalize(light_direction)

    diffuse = max(0.0, np.dot(normal, light_direction))

    intensity = (
        AMBIENT_STRENGTH
        + DIFFUSE_STRENGTH * diffuse
    )

    return intensity


def apply_lighting(base_rgb, intensity):
    """Apply light intensity to an RGB color."""

    base_rgb = np.asarray(base_rgb, dtype=float)

    result = base_rgb * intensity

    return tuple(
        np.clip(result, 0, 255).astype(int)
    )


def face_color(a, b, c, base_rgb, light_direction):
    """Calculate the flat-shaded RGB color of one triangle."""

    normal = calculate_face_normal(a, b, c)

    if np.linalg.norm(normal) < 1e-10:
        return (0, 0, 0)

    intensity = calculate_lighting(
        normal,
        light_direction
    )

    return apply_lighting(base_rgb, intensity)
