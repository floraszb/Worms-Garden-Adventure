
import numpy as np

from graphics.rasterizer import (
    create_frame,
    rasterize_textured_triangle,
    clip_triangle_near
)
from graphics.materials import (
    calculate_face_normal,
    calculate_lighting
)
from graphics.textures import load_texture
from world.maze3d import maze_to_wall_boxes


NEAR_PLANE = 0.1

# The light direction points from a surface toward the light source.
LIGHT_DIRECTION = np.array([-0.4, 1.0, -0.3], dtype=float)

# Each face has its own UV mapping.
FACE_UV = [
    (0.0, 0.0),
    (1.0, 0.0),
    (1.0, 1.0),
    (0.0, 1.0)
]

# Corner order for a box:
# 0 = (-x, -y, -z)    4 = (-x, -y, +z)
# 1 = (+x, -y, -z)    5 = (+x, -y, +z)
# 2 = (+x, +y, -z)    6 = (+x, +y, +z)
# 3 = (-x, +y, -z)    7 = (-x, +y, +z)

BOX_FACES = [
    (0, 3, 2, 1),  # Back (-Z)
    (4, 5, 6, 7),  # Front (+Z)
    (0, 4, 7, 3),  # Left (-X)
    (1, 2, 6, 5),  # Right (+X)
    (3, 7, 6, 2),  # Top (+Y)
    (0, 1, 5, 4),  # Bottom (-Y)
]


def camera_basis(camera_position, target):
    """Calculate the camera's right, up and forward directions."""
    position = np.asarray(camera_position, dtype=float)
    target = np.asarray(target, dtype=float)

    forward = target - position
    forward /= np.linalg.norm(forward)

    world_up = np.array([0.0, 1.0, 0.0])

    right = np.cross(world_up, forward)
    right /= np.linalg.norm(right)

    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    return right, up, forward


def world_to_camera(point, camera_position, basis):
    """Transform one world-space point into camera coordinates."""
    right, up, forward = basis

    relative = np.asarray(point, dtype=float) - camera_position

    return np.array([
        np.dot(relative, right),
        np.dot(relative, up),
        np.dot(relative, forward)
    ])



def perspective_project(
    point,
    width,
    height,
    focal_length,
    projection="perspective",
    ortho_scale=45.0
):
    """Project camera coordinates using perspective or orthographic projection."""
    x, y, z = point

    if z <= 0:
        return None

    if projection == "perspective":
        screen_x = width / 2 + focal_length * x / z
        screen_y = height / 2 - focal_length * y / z

    elif projection == "orthographic":
        screen_x = width / 2 + ortho_scale * x
        screen_y = height / 2 - ortho_scale * y

    else:
        raise ValueError("Projection must be perspective or orthographic.")

    return screen_x, screen_y, z


def clip_triangle_with_uv(camera_vertices, uv_coordinates):
    """
    Clip a triangle against the near plane while preserving UV coordinates.

    Each polygon vertex contains:
        (camera_position, u, v)
    """
    polygon = [
        (np.asarray(camera_vertices[i], dtype=float),
         uv_coordinates[i][0],
         uv_coordinates[i][1])
        for i in range(3)
    ]

    clipped = []

    for index in range(len(polygon)):
        current = polygon[index]
        following = polygon[(index + 1) % len(polygon)]

        current_inside = current[0][2] >= NEAR_PLANE
        following_inside = following[0][2] >= NEAR_PLANE

        if current_inside != following_inside:
            t = (
                (NEAR_PLANE - current[0][2])
                / (following[0][2] - current[0][2])
            )

            position = current[0] + t * (following[0] - current[0])
            u = current[1] + t * (following[1] - current[1])
            v = current[2] + t * (following[2] - current[2])

            clipped.append((position, u, v))

        if following_inside:
            clipped.append(following)

    if len(clipped) < 3:
        return []

    # Convert the clipped polygon into triangles.
    triangles = []

    for index in range(1, len(clipped) - 1):
        triangles.append([
            clipped[0],
            clipped[index],
            clipped[index + 1]
        ])

    return triangles


def draw_world_triangle(
    image,
    depth_buffer,
    world_vertices,
    uv_coordinates,
    texture,
    camera_position,
    basis,
    focal_length,
    projection="perspective",
    ortho_scale=45.0
):
    """Transform, light, clip, project and rasterize one world triangle."""
    normal = calculate_face_normal(*world_vertices)

    if np.linalg.norm(normal) < 1e-10:
        return

    intensity = calculate_lighting(normal, LIGHT_DIRECTION)

    camera_vertices = [
        world_to_camera(vertex, camera_position, basis)
        for vertex in world_vertices
    ]

    clipped_triangles = clip_triangle_with_uv(
        camera_vertices,
        uv_coordinates
    )

    height, width, _ = image.shape

    for triangle in clipped_triangles:
        projected = [
            perspective_project(
                vertex[0],
                width,
                height,
                focal_length,
                projection,
                ortho_scale
            )
            for vertex in triangle
        ]

        clipped_uv = [
            (vertex[1], vertex[2])
            for vertex in triangle
        ]

        rasterize_textured_triangle(
            image,
            depth_buffer,
            projected,
            clipped_uv,
            texture,
            intensity,
            perspective_correct=(projection == "perspective")
        )


def draw_textured_quad(
    image,
    depth_buffer,
    vertices,
    texture,
    camera_position,
    basis,
    focal_length,
    uv_coordinates=None,
    projection="perspective",
    ortho_scale=45.0
):
    """Split a four-vertex surface into two textured triangles."""
    if uv_coordinates is None:
        uv_coordinates = FACE_UV

    # Triangle 1: vertices 0, 1, 2.
    draw_world_triangle(
        image, depth_buffer,
        [vertices[0], vertices[1], vertices[2]],
        [uv_coordinates[0], uv_coordinates[1], uv_coordinates[2]],
        texture, camera_position, basis, focal_length
    )

    # Triangle 2: vertices 0, 2, 3.
    draw_world_triangle(
        image, depth_buffer,
        [vertices[0], vertices[2], vertices[3]],
        [uv_coordinates[0], uv_coordinates[2], uv_coordinates[3]],
        texture, camera_position, basis, focal_length
    )


def box_vertices(center, size):
    """Generate the eight world-space corners of a wall box."""
    center = np.asarray(center, dtype=float)
    half = np.asarray(size, dtype=float) / 2

    x0, y0, z0 = center - half
    x1, y1, z1 = center + half

    return np.array([
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1]
    ])


def draw_wall_box(
    image,
    depth_buffer,
    wall,
    stone_texture,
    camera_position,
    basis,
    focal_length,
    projection="perspective",
    ortho_scale=45.0
):
    """Render all six faces of one wall box."""
    vertices = box_vertices(wall["center"], wall["size"])

    for face in BOX_FACES:
        quad = [vertices[index] for index in face]

        draw_textured_quad(
            image,
            depth_buffer,
            quad,
            stone_texture,
            camera_position,
            basis,
            focal_length
        )


def render_maze(
    maze,
    width=1000,
    height=700,
    camera_position=None,
    target=None,
    focal_length=650,
    projection="perspective",
    ortho_scale=45.0
):
    """
    Render a complete maze into a NumPy RGB image.

    Returns the image and its depth buffer.
    """
    rows = len(maze)
    cols = len(maze[0])

    if camera_position is None:
        camera_position = np.array([
            cols * 0.5 + 7,
            8,
            rows * 0.5 + 10
        ], dtype=float)

    if target is None:
        target = np.array([
            cols * 0.5,
            0.0,
            rows * 0.5
        ], dtype=float)

    camera_position = np.asarray(camera_position, dtype=float)
    target = np.asarray(target, dtype=float)

    basis = camera_basis(camera_position, target)

    image, depth_buffer = create_frame(width, height)

    grass_texture = load_texture("grass.png")
    stone_texture = load_texture("stone.png")

    # Draw the ground as one large surface.
    ground = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, float(rows)]),
        np.array([float(cols), 0.0, float(rows)]),
        np.array([float(cols), 0.0, 0.0])
    ]

    # UVs repeat the grass texture once per maze cell.
    ground_uv = [
        (0.0, 0.0),
        (0.0, float(rows)),
        (float(cols), float(rows)),
        (float(cols), 0.0)
    ]

    draw_textured_quad(
        image,
        depth_buffer,
        ground,
        grass_texture,
        camera_position,
        basis,
        focal_length,
        ground_uv
    )

    # Convert the maze's wall data into 3D wall boxes.
    walls = maze_to_wall_boxes(maze)

    # Render each wall with the stone texture.
    for wall in walls:
        draw_wall_box(
            image,
            depth_buffer,
            wall,
            stone_texture,
            camera_position,
            basis,
            focal_length
        )

    return image, depth_buffer
