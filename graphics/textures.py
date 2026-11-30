
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


TEXTURE_SIZE = 128


def create_grass_texture(
    output_path="grass.png",
    seed=12
):
    """Generate a procedural grass texture."""

    rng = random.Random(seed)

    image = Image.new(
        "RGB",
        (TEXTURE_SIZE, TEXTURE_SIZE),
        (38, 115, 52)
    )

    draw = ImageDraw.Draw(image)

    grass_colors = [
        (30, 90, 42),
        (54, 130, 63),
        (72, 148, 78),
        (42, 108, 48)
    ]

    for _ in range(900):
        x = rng.randrange(TEXTURE_SIZE)
        y = rng.randrange(TEXTURE_SIZE)

        tone = rng.choice(grass_colors)

        draw.line(
            (x, y, x + 1, y - 3),
            fill=tone
        )

    image.save(output_path)

    return image


def create_stone_texture(
    output_path="stone.png",
    seed=24
):
    """Generate a procedural stone texture."""

    rng = random.Random(seed)

    image = Image.new(
        "RGB",
        (TEXTURE_SIZE, TEXTURE_SIZE),
        (105, 105, 105)
    )

    draw = ImageDraw.Draw(image)

    stone_colors = [
        (85, 85, 85),
        (115, 112, 105),
        (135, 130, 120),
        (95, 100, 105)
    ]

    for _ in range(350):
        x = rng.randrange(TEXTURE_SIZE)
        y = rng.randrange(TEXTURE_SIZE)

        radius = rng.randrange(1, 4)

        draw.ellipse(
            (
                x - radius,
                y - radius,
                x + radius,
                y + radius
            ),
            fill=rng.choice(stone_colors)
        )

    image.save(output_path)

    return image


@lru_cache(maxsize=8)
def _load_texture_cached(path_string):
    image = Image.open(path_string).convert("RGB")
    texture = np.asarray(image, dtype=np.uint8).copy()
    texture.setflags(write=False)
    return texture


def load_texture(path):
    """Load a texture once, resolving relative paths from the project root."""
    texture_path = Path(path)
    if not texture_path.is_absolute():
        texture_path = Path(__file__).resolve().parents[1] / texture_path
    return _load_texture_cached(str(texture_path.resolve()))


def sample_texture(texture, u, v):
    """
    Sample a texture using normalized UV coordinates.

    u: horizontal coordinate
    v: vertical coordinate

    Both coordinates repeat from 0 to 1.
    """

    texture_height, texture_width, _ = texture.shape

    u = u % 1.0
    v = v % 1.0

    texture_x = min(
        int(u * texture_width),
        texture_width - 1
    )

    texture_y = min(
        int(v * texture_height),
        texture_height - 1
    )

    return texture[texture_y, texture_x]


def perspective_correct_uv(
    weights,
    depths,
    uv_coordinates
):
    """
    Interpolate UV coordinates correctly under perspective.

    weights: barycentric weights (wa, wb, wc)
    depths: camera-space depths (za, zb, zc)
    uv_coordinates: [(ua, va), (ub, vb), (uc, vc)]
    """

    wa, wb, wc = weights
    za, zb, zc = depths

    ua, va = uv_coordinates[0]
    ub, vb = uv_coordinates[1]
    uc, vc = uv_coordinates[2]

    inverse_z = (
        wa / za +
        wb / zb +
        wc / zc
    )

    if inverse_z <= 0:
        raise ValueError("Invalid interpolated depth")

    u = (
        wa * ua / za +
        wb * ub / zb +
        wc * uc / zc
    ) / inverse_z

    v = (
        wa * va / za +
        wb * vb / zb +
        wc * vc / zc
    ) / inverse_z

    return u, v
