
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


TEXTURE_SIZE = 128


def _noisy_rgb(base, variation, seed, size=TEXTURE_SIZE):
    """Return a softly varied RGB texture without external image assets."""
    import numpy as np

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, variation, (size, size, 1))
    pixels = np.asarray(base, dtype=float)[None, None, :] + noise
    pixels += rng.normal(0.0, variation * 0.30, (size, size, 3))
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), "RGB")


def create_grass_texture(output_path="grass.png", seed=12):
    """Generate a calmer, softer meadow texture for the stylized art direction."""
    rng = random.Random(seed)
    image = _noisy_rgb((112, 166, 91), 2.8, seed)
    draw = ImageDraw.Draw(image)

    grass_colors = (
        (91, 145, 78), (102, 157, 83), (125, 174, 96),
        (132, 180, 103), (94, 151, 78), (145, 184, 111),
    )
    # Broad, low-contrast strokes read as grass without creating visual noise.
    for _ in range(210):
        x = rng.randrange(TEXTURE_SIZE)
        y = rng.randrange(TEXTURE_SIZE)
        tone = rng.choice(grass_colors)
        draw.line((x, y, x + rng.choice((-2, -1, 0, 1, 2)),
                   y - rng.randrange(2, 6)), fill=tone, width=1)

    # A few tiny flowers add colour while leaving most of the lawn uncluttered.
    flower_palette = ((244, 181, 202), (242, 225, 169), (198, 185, 231))
    for _ in range(5):
        x = rng.randrange(7, TEXTURE_SIZE - 7)
        y = rng.randrange(7, TEXTURE_SIZE - 7)
        color = rng.choice(flower_palette)
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)
        draw.point((x, y), fill=(250, 218, 125))

    image.save(output_path)
    return image


def create_stone_texture(output_path="stone.png", seed=24):
    """Generate larger softly bevelled stone blocks with a warm cartoon finish."""
    rng = random.Random(seed)
    image = _noisy_rgb((151, 153, 164), 2.8, seed)
    draw = ImageDraw.Draw(image)

    grout = (103, 111, 119)
    block_colors = (
        (184, 177, 181), (169, 174, 184), (194, 180, 173),
        (172, 184, 174), (160, 174, 188), (198, 188, 174),
    )
    rows = 3
    block_h = TEXTURE_SIZE // rows
    block_w = TEXTURE_SIZE // 3
    for row in range(rows):
        offset = 0 if row % 2 == 0 else -(block_w // 2)
        for column in range(4):
            x0 = max(0, column * block_w + offset + 2)
            x1 = min(TEXTURE_SIZE - 1, x0 + block_w - 4)
            y0 = row * block_h + 2
            y1 = min(TEXTURE_SIZE - 1, y0 + block_h - 4)
            if x1 <= x0 + 6 or y1 <= y0 + 6:
                continue
            color = rng.choice(block_colors)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=5, fill=color,
                                   outline=grout, width=2)
            draw.line((x0 + 6, y0 + 4, x1 - 6, y0 + 4),
                      fill=(218, 207, 197), width=2)
            draw.line((x0 + 5, y1 - 3, x1 - 5, y1 - 3),
                      fill=(137, 143, 153), width=1)

    image.save(output_path)
    return image


def create_moss_texture(output_path="moss.png", seed=36):
    """Generate a soft moss texture for the tops of the maze walls."""
    rng = random.Random(seed)
    image = _noisy_rgb((80, 145, 81), 8.0, seed)
    draw = ImageDraw.Draw(image)
    moss_colors = ((43, 107, 62), (76, 150, 83), (107, 168, 91), (89, 137, 68))
    for _ in range(720):
        x = rng.randrange(TEXTURE_SIZE)
        y = rng.randrange(TEXTURE_SIZE)
        radius = rng.choice((1, 1, 2, 3))
        color = rng.choice(moss_colors)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    for _ in range(18):
        x = rng.randrange(TEXTURE_SIZE)
        y = rng.randrange(TEXTURE_SIZE)
        draw.line((x, y, x + rng.randrange(-3, 4), y - rng.randrange(2, 7)),
                  fill=(128, 176, 103), width=1)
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
