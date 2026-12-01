
import numpy as np
from graphics.textures import sample_texture, perspective_correct_uv
from graphics.materials import apply_lighting


def edge_function(a, b, point):
    """Calculate the signed area contribution of an edge."""
    return (
        (point[0] - a[0]) * (b[1] - a[1])
        - (point[1] - a[1]) * (b[0] - a[0])
    )


def barycentric(point, a, b, c):
    """
    Calculate the barycentric weights of a 2D point
    relative to triangle ABC.
    """
    area = edge_function(a, b, c)

    if abs(area) < 1e-9:
        return None

    wa = edge_function(b, c, point) / area
    wb = edge_function(c, a, point) / area
    wc = edge_function(a, b, point) / area

    if min(wa, wb, wc) < -1e-8:
        return None

    return wa, wb, wc


def create_frame(width, height, background=(17, 21, 32)):
    """Create a color image and an empty depth buffer."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = background

    depth_buffer = np.full(
        (height, width),
        np.inf,
        dtype=float
    )

    return image, depth_buffer


def rasterize_triangle(
    image,
    depth_buffer,
    projected_vertices,
    color,
    perspective_correct=True,
):
    """Rasterize a solid triangle with vectorized barycentric and depth tests."""
    height, width, _ = image.shape
    a, b, c = [np.asarray(vertex, dtype=float) for vertex in projected_vertices]

    area = edge_function(a, b, c)
    if abs(area) < 1e-9:
        return

    min_x = max(0, int(np.floor(min(a[0], b[0], c[0]))))
    max_x = min(width - 1, int(np.ceil(max(a[0], b[0], c[0]))))
    min_y = max(0, int(np.floor(min(a[1], b[1], c[1]))))
    max_y = min(height - 1, int(np.ceil(max(a[1], b[1], c[1]))))
    if min_x > max_x or min_y > max_y:
        return

    xs = np.arange(min_x, max_x + 1, dtype=float) + 0.5
    ys = np.arange(min_y, max_y + 1, dtype=float) + 0.5
    px, py = np.meshgrid(xs, ys)

    wa = ((px - b[0]) * (c[1] - b[1]) - (py - b[1]) * (c[0] - b[0])) / area
    wb = ((px - c[0]) * (a[1] - c[1]) - (py - c[1]) * (a[0] - c[0])) / area
    wc = 1.0 - wa - wb
    inside = (wa >= -1e-8) & (wb >= -1e-8) & (wc >= -1e-8)
    if not np.any(inside):
        return

    if perspective_correct:
        inverse_depth = wa / a[2] + wb / b[2] + wc / c[2]
        valid = inside & (inverse_depth > 0.0)
        depth = np.full(inverse_depth.shape, np.inf, dtype=float)
        depth[valid] = 1.0 / inverse_depth[valid]
    else:
        depth = wa * a[2] + wb * b[2] + wc * c[2]
        valid = inside

    target_depth = depth_buffer[min_y:max_y + 1, min_x:max_x + 1]
    update = valid & (depth < target_depth)
    if not np.any(update):
        return

    target_depth[update] = depth[update]
    target_image = image[min_y:max_y + 1, min_x:max_x + 1]
    target_image[update] = np.asarray(color, dtype=np.uint8)



def sample_texture_bilinear(texture, u, v):
    """Sample a repeating RGB texture with smooth bilinear filtering.

    ``u`` and ``v`` may be scalars or NumPy arrays.  The returned value has
    the broadcast UV shape followed by an RGB channel dimension.
    """
    texture_height, texture_width, _ = texture.shape
    tex_x = np.mod(u, 1.0) * texture_width - 0.5
    tex_y = np.mod(v, 1.0) * texture_height - 0.5
    x0 = np.floor(tex_x).astype(np.int32)
    y0 = np.floor(tex_y).astype(np.int32)
    fx = np.asarray(tex_x - x0)[..., None]
    fy = np.asarray(tex_y - y0)[..., None]
    x0 %= texture_width
    y0 %= texture_height
    x1 = (x0 + 1) % texture_width
    y1 = (y0 + 1) % texture_height

    c00 = texture[y0, x0].astype(float)
    c10 = texture[y0, x1].astype(float)
    c01 = texture[y1, x0].astype(float)
    c11 = texture[y1, x1].astype(float)
    top = c00 * (1.0 - fx) + c10 * fx
    bottom = c01 * (1.0 - fx) + c11 * fx
    return top * (1.0 - fy) + bottom * fy

def rasterize_textured_triangle(
    image,
    depth_buffer,
    projected_vertices,
    uv_coordinates,
    texture,
    light_intensity=1.0,
    perspective_correct=True,
):
    """Rasterize a textured triangle using vectorized interpolation and Z-testing."""
    height, width, _ = image.shape
    a, b, c = [np.asarray(vertex, dtype=float) for vertex in projected_vertices]

    if len(uv_coordinates) != 3:
        raise ValueError("A triangle must have exactly three UV coordinates.")
    if min(a[2], b[2], c[2]) <= 0:
        raise ValueError("Projected vertex depths must be positive.")

    area = edge_function(a, b, c)
    if abs(area) < 1e-9:
        return

    min_x = max(0, int(np.floor(min(a[0], b[0], c[0]))))
    max_x = min(width - 1, int(np.ceil(max(a[0], b[0], c[0]))))
    min_y = max(0, int(np.floor(min(a[1], b[1], c[1]))))
    max_y = min(height - 1, int(np.ceil(max(a[1], b[1], c[1]))))
    if min_x > max_x or min_y > max_y:
        return

    xs = np.arange(min_x, max_x + 1, dtype=float) + 0.5
    ys = np.arange(min_y, max_y + 1, dtype=float) + 0.5
    px, py = np.meshgrid(xs, ys)

    wa = ((px - b[0]) * (c[1] - b[1]) - (py - b[1]) * (c[0] - b[0])) / area
    wb = ((px - c[0]) * (a[1] - c[1]) - (py - c[1]) * (a[0] - c[0])) / area
    wc = 1.0 - wa - wb
    inside = (wa >= -1e-8) & (wb >= -1e-8) & (wc >= -1e-8)
    if not np.any(inside):
        return

    za, zb, zc = a[2], b[2], c[2]
    if perspective_correct:
        inverse_depth = wa / za + wb / zb + wc / zc
        valid = inside & (inverse_depth > 0.0)
        depth = np.full(inverse_depth.shape, np.inf, dtype=float)
        depth[valid] = 1.0 / inverse_depth[valid]
    else:
        depth = wa * za + wb * zb + wc * zc
        valid = inside

    target_depth = depth_buffer[min_y:max_y + 1, min_x:max_x + 1]
    update = valid & (depth < target_depth)
    if not np.any(update):
        return

    uvs = np.asarray(uv_coordinates, dtype=float)
    if perspective_correct:
        # Outside-triangle pixels can have zero/negative inverse depth.
        # They are not written, but use a safe denominator to avoid warnings.
        safe_inverse_depth = np.where(inverse_depth > 0.0, inverse_depth, 1.0)
        u = (wa * uvs[0, 0] / za + wb * uvs[1, 0] / zb + wc * uvs[2, 0] / zc) / safe_inverse_depth
        v = (wa * uvs[0, 1] / za + wb * uvs[1, 1] / zb + wc * uvs[2, 1] / zc) / safe_inverse_depth
    else:
        u = wa * uvs[0, 0] + wb * uvs[1, 0] + wc * uvs[2, 0]
        v = wa * uvs[0, 1] + wb * uvs[1, 1] + wc * uvs[2, 1]

    # Bilinear filtering smooths texel transitions and wraps at texture edges.
    sampled = sample_texture_bilinear(texture, u, v) * float(light_intensity)
    shaded = np.clip(sampled, 0, 255).astype(np.uint8)

    target_depth[update] = depth[update]
    target_image = image[min_y:max_y + 1, min_x:max_x + 1]
    target_image[update] = shaded[update]


def clip_triangle_near(triangle, near=0.1):
    """
    Clip a camera-space triangle against the near plane.

    Returns zero, one, or two triangles.
    """
    points = [
        np.asarray(point, dtype=float)
        for point in triangle
    ]

    visible = []

    for start, end in zip(points, points[1:] + points[:1]):
        start_inside = start[2] >= near
        end_inside = end[2] >= near

        if start_inside != end_inside:
            t = (near - start[2]) / (end[2] - start[2])
            intersection = start + t * (end - start)
            visible.append(intersection)

        if end_inside:
            visible.append(end)

    if len(visible) < 3:
        return []

    # Triangulate the resulting polygon as a triangle fan.
    result = []

    for index in range(1, len(visible) - 1):
        result.append([
            visible[0],
            visible[index],
            visible[index + 1]
        ])

    return result
