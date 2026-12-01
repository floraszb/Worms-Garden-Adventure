"""CPU software renderer for the textured 3D maze."""

import numpy as np

from graphics.camera import camera_basis, world_to_camera
from graphics.materials import calculate_face_normal, calculate_lighting
from graphics.mesh import create_cube, transform_mesh
from graphics.rasterizer import (
    create_frame, rasterize_triangle, rasterize_textured_triangle, clip_triangle_near,
)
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


def draw_wall_box(image, depth_buffer, wall, stone_texture,
                  camera_position, basis, focal_length,
                  projection="perspective", ortho_scale=45.0):
    """Render visible wall faces; back-face culling avoids hidden work."""
    vertices = box_vertices(wall["center"], wall["size"])

    for face in BOX_FACES:
        quad = [vertices[index] for index in face]
        normal = calculate_face_normal(quad[0], quad[1], quad[2])
        face_center = np.mean(quad, axis=0)

        # Outward-facing surfaces point toward the camera.
        if np.dot(normal, np.asarray(camera_position) - face_center) <= 0.0:
            continue

        # Use the contrasting stone texture on every face.  A moss cap
        # blended visually into the grass and made wall boundaries unclear.
        draw_textured_quad(
            image, depth_buffer, quad, stone_texture,
            camera_position, basis, focal_length,
            projection=projection, ortho_scale=ortho_scale,
        )




def draw_solid_world_triangle(image, depth_buffer, world_vertices, color,
                              camera_position, basis, focal_length,
                              projection="perspective", ortho_scale=45.0):
    """Flat-shade and depth-rasterize a real 3D triangle without texture sampling."""
    camera_vertices = np.asarray([
        world_to_camera(vertex, camera_position, basis=basis)
        for vertex in world_vertices
    ], dtype=float)
    if np.all(camera_vertices[:, 2] >= NEAR_PLANE):
        clipped_triangles = [camera_vertices]
    else:
        clipped_triangles = clip_triangle_near(camera_vertices, NEAR_PLANE)

    height, width, _ = image.shape
    for triangle in clipped_triangles:
        projected = [
            project_camera_point(
                vertex, width, height, focal_length,
                projection=projection, ortho_scale=ortho_scale,
            )
            for vertex in triangle
        ]
        if any(vertex is None for vertex in projected):
            continue
        rasterize_triangle(image, depth_buffer, projected, color)


def draw_solid_wall_box(image, depth_buffer, wall, camera_position, basis,
                        focal_length, projection="perspective", ortho_scale=45.0):
    """Render a stone wall as flat-shaded 3D triangles for the moving view."""
    vertices = box_vertices(wall["center"], wall["size"])
    center = np.asarray(wall["center"], dtype=float)
    variation = ((int(round(center[0] * 7.0 + center[2] * 11.0)) % 5) - 2) * 3.0
    base_color = np.array([145.0, 145.0, 158.0]) + variation
    camera_position = np.asarray(camera_position, dtype=float)
    for face in BOX_FACES:
        quad = [vertices[index] for index in face]
        normal = calculate_face_normal(quad[0], quad[1], quad[2])
        face_center = np.mean(quad, axis=0)
        if np.dot(normal, camera_position - face_center) <= 0.0:
            continue
        diffuse = max(0.0, float(np.dot(normal, LIGHT_DIRECTION)))
        intensity = 0.56 + 0.44 * diffuse
        color = tuple(np.clip(base_color * intensity, 0, 255).astype(np.uint8))
        draw_solid_world_triangle(
            image, depth_buffer, [quad[0], quad[1], quad[2]], color,
            camera_position, basis, focal_length, projection, ortho_scale,
        )
        draw_solid_world_triangle(
            image, depth_buffer, [quad[0], quad[2], quad[3]], color,
            camera_position, basis, focal_length, projection, ortho_scale,
        )

def wall_intersects_view(wall, camera_position, basis, width, height,
                         focal_length, projection="perspective",
                         ortho_scale=45.0, max_view_distance=None):
    """Cheap bounding-sphere test for a wall box against the camera frustum."""
    center = np.asarray(wall["center"], dtype=float)
    half_size = np.asarray(wall["size"], dtype=float) * 0.5
    radius = float(np.linalg.norm(half_size))
    relative = center - np.asarray(camera_position, dtype=float)
    right, up, forward = basis
    camera_x = float(np.dot(relative, right))
    camera_y = float(np.dot(relative, up))
    camera_z = float(np.dot(relative, forward))

    if camera_z + radius < NEAR_PLANE:
        return False
    if max_view_distance is not None and camera_z - radius > max_view_distance:
        return False

    if projection == "perspective":
        visible_depth = max(NEAR_PLANE, camera_z + radius)
        horizontal_limit = (width * 0.5 / focal_length) * visible_depth + radius
        vertical_limit = (height * 0.5 / focal_length) * visible_depth + radius
    else:
        horizontal_limit = width * 0.5 / ortho_scale + radius
        vertical_limit = height * 0.5 / ortho_scale + radius

    return abs(camera_x) <= horizontal_limit and abs(camera_y) <= vertical_limit

def render_maze(maze, width=1000, height=700, camera_position=None,
                target=None, focal_length=650, projection="perspective",
                ortho_scale=45.0, include_landscape=True,
                include_clouds=True, wall_boxes=None, frustum_cull=False,
                max_view_distance=None, fast_mode=False):
    """Render the textured maze and return its RGB image and depth buffer.

    ``include_landscape`` and ``include_clouds`` can be disabled for the
    moving first-person camera, where the maze walls and floor matter most.
    Supplying ``wall_boxes`` reuses the level's already-built collision boxes.
    """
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

    # Soft pastel cloud wisps are part of the background only.  The moving
    # first-person view skips this screen-space background work for speed.
    if include_clouds:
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
        image[:] = np.clip(
            image.astype(float) * (1.0 - cloud_field) + cloud_tint * cloud_field,
            0, 255,
        ).astype(np.uint8)

    # Cached texture arrays are shared across normal renders; the fast moving
    # camera uses solid triangle colors to avoid a full-frame texture sampler.
    if not fast_mode:
        grass_texture = load_texture("grass.png")
        stone_texture = load_texture("stone.png")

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
        (left * 0.32, near * 0.32),
        (left * 0.32, far * 0.32),
        (right * 0.32, far * 0.32),
        (right * 0.32, near * 0.32),
    ]
    if fast_mode:
        draw_solid_world_triangle(
            image, depth_buffer, [ground[0], ground[1], ground[2]],
            (104, 151, 92), camera_position, basis, focal_length,
            projection, ortho_scale,
        )
        draw_solid_world_triangle(
            image, depth_buffer, [ground[0], ground[2], ground[3]],
            (104, 151, 92), camera_position, basis, focal_length,
            projection, ortho_scale,
        )
    else:
        draw_textured_quad(
            image, depth_buffer, ground, grass_texture,
            camera_position, basis, focal_length, ground_uv,
            projection=projection, ortho_scale=ortho_scale,
        )

    # Static scenery is baked into the cached maze framebuffer, so it is only
    # rasterized again when the camera or level changes.
    if include_landscape:
        render_landscape(
            image, depth_buffer, cols, rows, camera_position, target,
            focal_length, projection=projection, ortho_scale=ortho_scale,
        )

    active_wall_boxes = maze_to_wall_boxes(maze) if wall_boxes is None else wall_boxes
    for wall in active_wall_boxes:
        if frustum_cull and not wall_intersects_view(
            wall, camera_position, basis, width, height, focal_length,
            projection=projection, ortho_scale=ortho_scale,
            max_view_distance=max_view_distance,
        ):
            continue
        if fast_mode:
            draw_solid_wall_box(
                image, depth_buffer, wall, camera_position, basis,
                focal_length, projection=projection, ortho_scale=ortho_scale,
            )
        else:
            draw_wall_box(
                image, depth_buffer, wall, stone_texture,
                camera_position, basis, focal_length,
                projection=projection, ortho_scale=ortho_scale,
            )

    return image, depth_buffer
