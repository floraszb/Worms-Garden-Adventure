"""CPU software renderer for the textured 3D maze."""

import numpy as np

from graphics.camera import camera_basis, world_to_camera
from graphics.materials import calculate_face_normal, calculate_lighting
from graphics.mesh import create_cube, transform_mesh
from graphics.rasterizer import create_frame, rasterize_textured_triangle
from graphics.textures import load_texture
from graphics.transforms import compose_transform
from graphics.landscape import render_landscape
from world.maze3d import maze_to_wall_boxes


NEAR_PLANE = 0.1
LIGHT_DIRECTION = np.array([-0.4, 1.0, -0.3], dtype=float)
FACE_UV = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

# Winding is outward-facing for all six faces.
BOX_FACES = [
    (0, 3, 2, 1),  # Back (-Z)
    (4, 5, 6, 7),  # Front (+Z)
    (0, 4, 7, 3),  # Left (-X)
    (1, 2, 6, 5),  # Right (+X)
    (3, 7, 6, 2),  # Top (+Y)
    (0, 1, 5, 4),  # Bottom (-Y)
]

_UNIT_CUBE = create_cube()


def project_camera_point(point, width, height, focal_length,
                         projection="perspective", ortho_scale=45.0):
    """Project a camera-space point; camera forward is positive Z."""
    x, y, z = np.asarray(point, dtype=float)
    if z <= NEAR_PLANE:
        return None

    if projection == "perspective":
        screen_x = width * 0.5 + focal_length * x / z
        screen_y = height * 0.5 - focal_length * y / z
    elif projection == "orthographic":
        screen_x = width * 0.5 + ortho_scale * x
        screen_y = height * 0.5 - ortho_scale * y
    else:
        raise ValueError("Projection must be 'perspective' or 'orthographic'.")

    return screen_x, screen_y, z


def clip_triangle_with_uv(camera_vertices, uv_coordinates):
    """Clip a textured triangle against the near plane, preserving UVs."""
    polygon = [
        (np.asarray(camera_vertices[i], dtype=float),
         float(uv_coordinates[i][0]), float(uv_coordinates[i][1]))
        for i in range(3)
    ]
    clipped = []

    for index in range(len(polygon)):
        current = polygon[index]
        following = polygon[(index + 1) % len(polygon)]
        current_inside = current[0][2] >= NEAR_PLANE
        following_inside = following[0][2] >= NEAR_PLANE

        if current_inside != following_inside:
            denominator = following[0][2] - current[0][2]
            t = (NEAR_PLANE - current[0][2]) / denominator
            position = current[0] + t * (following[0] - current[0])
            u = current[1] + t * (following[1] - current[1])
            v = current[2] + t * (following[2] - current[2])
            clipped.append((position, u, v))

        if following_inside:
            clipped.append(following)

    if len(clipped) < 3:
        return []

    return [
        [clipped[0], clipped[index], clipped[index + 1]]
        for index in range(1, len(clipped) - 1)
    ]


def draw_world_triangle(image, depth_buffer, world_vertices, uv_coordinates,
                        texture, camera_position, basis, focal_length,
                        projection="perspective", ortho_scale=45.0):
    """Transform, shade, clip, project, and rasterize one world triangle."""
    normal = calculate_face_normal(*world_vertices)
    if np.linalg.norm(normal) < 1e-10:
        return

    intensity = min(1.0, calculate_lighting(normal, LIGHT_DIRECTION) * 1.20 + 0.05)
    camera_vertices = [
        world_to_camera(vertex, camera_position, basis=basis)
        for vertex in world_vertices
    ]
    clipped_triangles = clip_triangle_with_uv(camera_vertices, uv_coordinates)
    height, width, _ = image.shape

    for triangle in clipped_triangles:
        projected = [
            project_camera_point(
                vertex[0], width, height, focal_length,
                projection=projection, ortho_scale=ortho_scale,
            )
            for vertex in triangle
        ]
        if any(vertex is None for vertex in projected):
            continue

        rasterize_textured_triangle(
            image,
            depth_buffer,
            projected,
            [(vertex[1], vertex[2]) for vertex in triangle],
            texture,
            intensity,
            perspective_correct=(projection == "perspective"),
        )


def draw_textured_quad(image, depth_buffer, vertices, texture,
                       camera_position, basis, focal_length,
                       uv_coordinates=None, projection="perspective",
                       ortho_scale=45.0):
    """Split a four-corner surface into two textured triangles."""
    if uv_coordinates is None:
        uv_coordinates = FACE_UV

    draw_world_triangle(
        image, depth_buffer,
        [vertices[0], vertices[1], vertices[2]],
        [uv_coordinates[0], uv_coordinates[1], uv_coordinates[2]],
        texture, camera_position, basis, focal_length, projection, ortho_scale,
    )
    draw_world_triangle(
        image, depth_buffer,
        [vertices[0], vertices[2], vertices[3]],
        [uv_coordinates[0], uv_coordinates[2], uv_coordinates[3]],
        texture, camera_position, basis, focal_length, projection, ortho_scale,
    )


def box_vertices(center, size):
    """Create world-space wall corners via the shared cube mesh/model matrix."""
    model_matrix = compose_transform(
        position=center,
        rotation=(0.0, 0.0, 0.0),
        object_scale=size,
    )
    return transform_mesh(_UNIT_CUBE, model_matrix)


def draw_wall_box(image, depth_buffer, wall, stone_texture, moss_texture,
                  camera_position, basis, focal_length,
                  projection="perspective", ortho_scale=45.0):
    """Render visible wall faces; back-face culling avoids hidden work."""
    vertices = box_vertices(wall["center"], wall["size"])

    for face_index, face in enumerate(BOX_FACES):
        quad = [vertices[index] for index in face]
        normal = calculate_face_normal(quad[0], quad[1], quad[2])
        face_center = np.mean(quad, axis=0)

        # Outward-facing surfaces point toward the camera.
        if np.dot(normal, np.asarray(camera_position) - face_center) <= 0.0:
            continue

        # The upward-facing wall cap is carpeted with moss; the vertical
        # faces keep their enchanted stone-brick texture.
        face_texture = moss_texture if face_index == 4 else stone_texture
        draw_textured_quad(
            image, depth_buffer, quad, face_texture,
            camera_position, basis, focal_length,
            projection=projection, ortho_scale=ortho_scale,
        )


def render_maze(maze, width=1000, height=700, camera_position=None,
                target=None, focal_length=650, projection="perspective",
                ortho_scale=45.0):
    """Render the textured maze and return its RGB image and depth buffer."""
    if not maze or not maze[0]:
        raise ValueError("Maze must contain at least one row and one column.")
    if width <= 0 or height <= 0:
        raise ValueError("Render dimensions must be positive.")
    if projection not in ("perspective", "orthographic"):
        raise ValueError("Projection must be 'perspective' or 'orthographic'.")
    if focal_length <= 0 or ortho_scale <= 0:
        raise ValueError("Projection scales must be positive.")

    rows = len(maze)
    cols = len(maze[0])
    if any(len(row) != cols for row in maze):
        raise ValueError("Maze rows must all have the same number of columns.")

    if camera_position is None:
        camera_position = np.array([cols * 0.5 + 7, 8, rows * 0.5 + 10], dtype=float)
    if target is None:
        target = np.array([cols * 0.5, 0.0, rows * 0.5], dtype=float)

    camera_position = np.asarray(camera_position, dtype=float)
    target = np.asarray(target, dtype=float)
    basis = camera_basis(camera_position, target)
    image, depth_buffer = create_frame(width, height)

    # A gentle lavender-to-peach twilight gradient remains visible above the
    # garden floor.  It gives the world a warm storybook atmosphere without
    # requiring a skybox texture or any external asset.
    sky_top = np.array([119.0, 127.0, 177.0])
    sky_horizon = np.array([235.0, 187.0, 177.0])
    gradient = np.linspace(0.0, 1.0, height, dtype=float)[:, None, None]
    sky_rows = sky_top[None, None, :] * (1.0 - gradient) + sky_horizon[None, None, :] * gradient
    image[:] = np.clip(sky_rows, 0, 255).astype(np.uint8)

    # Soft pastel cloud wisps are part of the background only; the depth buffer
    # keeps all world geometry correctly in front of them.
    yy, xx = np.mgrid[0:height, 0:width]
    cloud_field = np.zeros((height, width), dtype=float)
    for cx, cy, rx, ry, strength in (
        (0.18 * width, 0.20 * height, 0.11 * width, 0.055 * height, 0.30),
        (0.70 * width, 0.15 * height, 0.15 * width, 0.060 * height, 0.26),
        (0.91 * width, 0.31 * height, 0.09 * width, 0.045 * height, 0.22),
    ):
        cloud_field += strength * np.exp(
            -0.5 * (((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2)
        )
    cloud_field = np.clip(cloud_field, 0.0, 0.24)[..., None]
    cloud_tint = np.array([255.0, 226.0, 222.0])[None, None, :]
    image[:] = np.clip(image.astype(float) * (1.0 - cloud_field) + cloud_tint * cloud_field, 0, 255).astype(np.uint8)

    # Cached texture arrays are shared across renders; files are not reopened.
    grass_texture = load_texture("grass.png")
    stone_texture = load_texture("stone.png")
    moss_texture = load_texture("moss.png")

    # The lawn extends well beyond the walls to create a real garden setting.
    # The decorative props are placed in this outer ring, never in the maze.
    garden_margin = 16.0
    left = -garden_margin
    right = float(cols) + garden_margin
    near = -garden_margin
    far = float(rows) + garden_margin
    ground = [
        np.array([left, 0.0, near]),
        np.array([left, 0.0, far]),
        np.array([right, 0.0, far]),
        np.array([right, 0.0, near]),
    ]
    ground_uv = [
        (left, near), (left, far), (right, far), (right, near),
    ]
    draw_textured_quad(
        image, depth_buffer, ground, grass_texture,
        camera_position, basis, focal_length, ground_uv,
        projection=projection, ortho_scale=ortho_scale,
    )

    # Static scenery is baked into the cached maze framebuffer, so it is only
    # rasterized again when the camera or level changes.
    render_landscape(
        image, depth_buffer, cols, rows, camera_position, target,
        focal_length, projection=projection, ortho_scale=ortho_scale,
    )

    for wall in maze_to_wall_boxes(maze):
        draw_wall_box(
            image, depth_buffer, wall, stone_texture, moss_texture,
            camera_position, basis, focal_length,
            projection=projection, ortho_scale=ortho_scale,
        )

    return image, depth_buffer
