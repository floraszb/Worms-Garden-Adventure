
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
    """Generate a lush, softly mottled grass texture with tiny wildflowers."""
    rng = random.Random(seed)
    image = _noisy_rgb((101, 153, 82), 5.5, seed)
    draw = ImageDraw.Draw(image)

    grass_colors = (
        (63, 119, 68), (79, 139, 75), (112, 164, 91),
        (124, 169, 96), (72, 128, 69), (139, 174, 101),
    )
    # Fine blades and soft ground flecks break up the repeating cell pattern.
    for _ in range(520):
        x = rng.randrange(TEXTURE_SIZE)
        y = rng.randrange(TEXTURE_SIZE)
        tone = rng.choice(grass_colors)
        draw.line((x, y, x + rng.choice((-1, 0, 1)), y - rng.randrange(1, 5)), fill=tone, width=1)

    # Small, sparse flowers make the floor feel like a storybook meadow.
    flower_palette = ((246, 190, 208), (235, 226, 178), (201, 190, 235), (245, 239, 218))
    for _ in range(8):
        x = rng.randrange(5, TEXTURE_SIZE - 5)
        y = rng.randrange(5, TEXTURE_SIZE - 5)
        color = rng.choice(flower_palette)
        radius = rng.choice((1, 2))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        draw.point((x, y), fill=(249, 218, 125))

    image.save(output_path)
    return image


def create_stone_texture(output_path="stone.png", seed=24):
    """Generate gently rounded lavender-grey fairy-stone brickwork."""
    rng = random.Random(seed)
    image = _noisy_rgb((139, 139, 150), 4.0, seed)
    draw = ImageDraw.Draw(image)

    grout = (91, 100, 105)
    draw.rectangle((0, 0, TEXTURE_SIZE - 1, TEXTURE_SIZE - 1), outline=grout, width=3)
    block_colors = (
        (176, 169, 171), (158, 163, 174), (187, 174, 171),
        (165, 176, 170), (151, 164, 177), (190, 181, 169),
    )
    rows = 4
    block_h = TEXTURE_SIZE // rows
    block_w = TEXTURE_SIZE // 4
    for row in range(rows):
        offset = 0 if row % 2 == 0 else -(block_w // 2)
        for column in range(5):
            x0 = max(0, column * block_w + offset + 2)
            x1 = min(TEXTURE_SIZE - 1, x0 + block_w - 4)
            y0 = row * block_h + 2
            y1 = min(TEXTURE_SIZE - 1, y0 + block_h - 4)
            if x1 <= x0 + 6 or y1 <= y0 + 6:
                continue
            color = rng.choice(block_colors)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=3, fill=color,
                                   outline=(119, 127, 137), width=2)
            # A narrow highlight along the upper edge gives each block a bevel.
            draw.line((x0 + 4, y0 + 3, x1 - 4, y0 + 3), fill=(211, 200, 190), width=1)
            for _ in range(8):
                sx = rng.randint(max(0, x0 + 3), min(TEXTURE_SIZE - 1, x1 - 3))
                sy = rng.randint(max(0, y0 + 4), min(TEXTURE_SIZE - 1, y1 - 3))
                shade = rng.choice(((127, 137, 144), (208, 192, 178), (142, 160, 151)))
                draw.point((sx, sy), fill=shade)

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
