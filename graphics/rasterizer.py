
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
    color
):
    """
    Draw a projected triangle using a depth buffer.

    projected_vertices contains three (x, y, depth) values.
    """
    height, width, _ = image.shape

    a = np.asarray(projected_vertices[0], dtype=float)
    b = np.asarray(projected_vertices[1], dtype=float)
    c = np.asarray(projected_vertices[2], dtype=float)

    # Only inspect pixels inside the triangle's bounding box.
    min_x = max(0, int(np.floor(min(a[0], b[0], c[0]))))
    max_x = min(width - 1, int(np.ceil(max(a[0], b[0], c[0]))))

    min_y = max(0, int(np.floor(min(a[1], b[1], c[1]))))
    max_y = min(height - 1, int(np.ceil(max(a[1], b[1], c[1]))))

    if min_x > max_x or min_y > max_y:
        return

    for py in range(min_y, max_y + 1):
        for px in range(min_x, max_x + 1):
            point = (px + 0.5, py + 0.5)

            weights = barycentric(point, a, b, c)

            if weights is None:
                continue

            wa, wb, wc = weights

            # Perspective-correct depth interpolation.
            inverse_depth = (
                wa / a[2]
                + wb / b[2]
                + wc / c[2]
            )

            if inverse_depth <= 0:
                continue

            depth = 1.0 / inverse_depth

            # Smaller depth means closer to the camera.
            if depth < depth_buffer[py, px]:
                depth_buffer[py, px] = depth
                image[py, px] = color



def rasterize_textured_triangle(
    image,
    depth_buffer,
    projected_vertices,
    uv_coordinates,
    texture,
    light_intensity=1.0,
    perspective_correct=True
):
    """Rasterize a textured triangle with selectable interpolation."""
    height, width, _ = image.shape

    a, b, c = [
        np.asarray(vertex, dtype=float)
        for vertex in projected_vertices
    ]

    if len(uv_coordinates) != 3:
        raise ValueError("A triangle must have exactly three UV coordinates.")

    if min(a[2], b[2], c[2]) <= 0:
        raise ValueError("Projected vertex depths must be positive.")

    min_x = max(0, int(np.floor(min(a[0], b[0], c[0]))))
    max_x = min(width - 1, int(np.ceil(max(a[0], b[0], c[0]))))
    min_y = max(0, int(np.floor(min(a[1], b[1], c[1]))))
    max_y = min(height - 1, int(np.ceil(max(a[1], b[1], c[1]))))

    if min_x > max_x or min_y > max_y:
        return

    for py in range(min_y, max_y + 1):
        for px in range(min_x, max_x + 1):
            weights = barycentric(
                (px + 0.5, py + 0.5),
                a, b, c
            )

            if weights is None:
                continue

            wa, wb, wc = weights
            za, zb, zc = a[2], b[2], c[2]

            if perspective_correct:
                inverse_depth = wa / za + wb / zb + wc / zc

                if inverse_depth <= 0:
                    continue

                depth = 1.0 / inverse_depth

                u, v = perspective_correct_uv(
                    weights,
                    (za, zb, zc),
                    uv_coordinates
                )
            else:
                # Orthographic projection: linear interpolation.
                depth = wa * za + wb * zb + wc * zc

                u = (
                    wa * uv_coordinates[0][0]
                    + wb * uv_coordinates[1][0]
                    + wc * uv_coordinates[2][0]
                )

                v = (
                    wa * uv_coordinates[0][1]
                    + wb * uv_coordinates[1][1]
                    + wc * uv_coordinates[2][1]
                )

            if depth >= depth_buffer[py, px]:
                continue

            base_color = sample_texture(texture, u, v)
            final_color = apply_lighting(base_color, light_intensity)

            image[py, px] = final_color
            depth_buffer[py, px] = depth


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
