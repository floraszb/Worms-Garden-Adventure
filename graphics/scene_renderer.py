"""Low-polygon 3D meshes for live gameplay objects."""

import math

import numpy as np

from graphics.camera import camera_basis
from graphics.mesh import create_cube, create_disc, create_uv_sphere, transform_mesh
from graphics.rasterizer import clip_triangle_near, rasterize_triangle
from graphics.transforms import compose_transform


_NEAR_PLANE = 0.1
_LIGHT_DIRECTION = np.array([-0.4, 1.0, -0.3], dtype=float)
_SPHERE = create_uv_sphere(slices=6, stacks=3)
_DISC = create_disc(segments=8)
_CUBE = create_cube()


def _project(point, width, height, focal_length, projection, ortho_scale):
    x, y, depth = point
    if depth <= _NEAR_PLANE:
        return None
    if projection == "perspective":
        return (
            width * 0.5 + focal_length * x / depth,
            height * 0.5 - focal_length * y / depth,
            depth,
        )
    return (
        width * 0.5 + ortho_scale * x,
        height * 0.5 - ortho_scale * y,
        depth,
    )


def draw_mesh(image, depth_buffer, mesh, position, object_scale, color,
              camera_position, basis, focal_length,
              rotation=(0.0, 0.0, 0.0), projection="perspective",
              ortho_scale=45.0, cull_backfaces=True):
    """Draw one transformed solid mesh into the scene color/depth buffers."""
    model_matrix = compose_transform(position, rotation, object_scale)
    world_vertices = transform_mesh(mesh, model_matrix)
    height, width, _ = image.shape
    camera_position = np.asarray(camera_position, dtype=float)

    # Mesh-local face normals/centers are computed once when the mesh is made.
    # The inverse-transpose normal matrix handles non-uniform object scaling.
    normal_matrix = np.linalg.inv(model_matrix[:3, :3]).T
    world_normals = (normal_matrix @ mesh.face_normals.T).T
    normal_lengths = np.linalg.norm(world_normals, axis=1)
    valid_normals = normal_lengths > 1e-10
    world_normals[valid_normals] /= normal_lengths[valid_normals, None]

    center_h = np.column_stack((mesh.face_centers, np.ones(len(mesh.face_centers))))
    world_centers = (model_matrix @ center_h.T).T[:, :3]
    view_vectors = camera_position - world_centers
    front_faces = valid_normals & (np.einsum("ij,ij->i", world_normals, view_vectors) > 0.0)
    if not cull_backfaces:
        front_faces = valid_normals

    light_direction = _LIGHT_DIRECTION / np.linalg.norm(_LIGHT_DIRECTION)
    light_values = 0.40 + 0.60 * np.maximum(0.0, world_normals @ light_direction)
    base_color = np.asarray(color, dtype=float)
    shaded_colors = np.clip(light_values[:, None] * base_color[None, :], 0, 255).astype(np.uint8)

    basis_matrix = np.vstack(basis)
    camera_vertices = (basis_matrix @ (world_vertices - camera_position).T).T

    for triangle_index in np.flatnonzero(front_faces):
        camera_triangle = camera_vertices[mesh.triangles[triangle_index]]
        if np.all(camera_triangle[:, 2] >= _NEAR_PLANE):
            clipped_triangles = [camera_triangle]
        else:
            clipped_triangles = clip_triangle_near(camera_triangle, _NEAR_PLANE)

        for clipped in clipped_triangles:
            projected = [
                _project(point, width, height, focal_length, projection, ortho_scale)
                for point in clipped
            ]
            if any(point is None for point in projected):
                continue
            rasterize_triangle(
                image,
                depth_buffer,
                projected,
                tuple(int(channel) for channel in shaded_colors[triangle_index]),
                perspective_correct=(projection == "perspective"),
            )


def _draw_sphere(image, depth, position, scale, color, camera_position,
                 basis, focal_length, projection, ortho_scale,
                 rotation=(0.0, 0.0, 0.0)):
    draw_mesh(
        image, depth, _SPHERE, position, scale, color,
        camera_position, basis, focal_length,
        rotation=rotation, projection=projection, ortho_scale=ortho_scale,
    )


def render_game_objects(image, depth_buffer, game, player_position,
                        player_heading, camera_position, target,
                        focal_length, projection="perspective",
                        ortho_scale=45.0):
    """Render water, apples, birds, worm, and start/finish as real 3D meshes.

    The function updates the supplied depth buffer, so objects correctly
    occlude one another and subsequent particles can be depth-tested too.
    """
    if projection not in ("perspective", "orthographic"):
        raise ValueError("Projection must be 'perspective' or 'orthographic'.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be an HxWx3 RGB array.")
    if depth_buffer.shape != image.shape[:2]:
        raise ValueError("Depth buffer dimensions must match the image.")

    camera_position = np.asarray(camera_position, dtype=float)
    basis = camera_basis(camera_position, target)

    # Flat low-polygon discs read as dark water pools on the ground.
    for hole in game.water_holes:
        center = hole.position.copy()
        center[1] = 0.012
        draw_mesh(
            image, depth_buffer, _DISC, center, (0.29, 1.0, 0.23),
            (47, 149, 160), camera_position, basis, focal_length,
            projection=projection, ortho_scale=ortho_scale,
        )
        inner_center = center + np.array([0.0, 0.006, 0.0])
        draw_mesh(
            image, depth_buffer, _DISC, inner_center, (0.17, 1.0, 0.13),
            (28, 93, 133), camera_position, basis, focal_length,
            projection=projection, ortho_scale=ortho_scale,
        )

    # Apples bob with the same position used by gameplay collision checks.
    for apple in game.apples:
        if apple.collected:
            continue
        center = apple.position_at(game.elapsed_time)
        apple_color = (207, 220, 237) if apple.kind == "silver" else (255, 190, 75)
        _draw_sphere(
            image, depth_buffer, center, (0.17, 0.205, 0.16),
            apple_color, camera_position, basis, focal_length,
            projection, ortho_scale,
        )
        stem_position = center + np.array([0.0, 0.205, 0.0])
        _draw_sphere(
            image, depth_buffer, stem_position, (0.022, 0.065, 0.022),
            (105, 68, 34), camera_position, basis, focal_length,
            projection, ortho_scale,
        )
        leaf_position = stem_position + np.array([0.075, 0.025, 0.0])
        _draw_sphere(
            image, depth_buffer, leaf_position, (0.075, 0.025, 0.040),
            (91, 177, 89), camera_position, basis, focal_length,
            projection, ortho_scale, rotation=(0.0, 0.0, -0.22),
        )

    # Birds: rounded bodies, heads, and animated 3D wing meshes.
    for bird in game.birds:
        heading = bird.heading()
        center = bird.position.copy()
        _draw_sphere(
            image, depth_buffer, center, (0.22, 0.105, 0.15),
            (104, 116, 153), camera_position, basis, focal_length,
            projection, ortho_scale, rotation=(0.0, heading, 0.0),
        )
        wing_angle = bird.wing_angle(game.elapsed_time)
        for side in (-1.0, 1.0):
            wing_position = center + np.array([side * 0.16, 0.025, -0.015])
            _draw_sphere(
                image, depth_buffer, wing_position, (0.18, 0.035, 0.105),
                (180, 145, 199), camera_position, basis, focal_length,
                projection, ortho_scale,
                rotation=(0.0, 0.0, side * wing_angle),
            )

    # Raised start/finish markers are simple 3D blocks with colored caps.
    rows = len(game.maze)
    cols = len(game.maze[0])
    markers = (
        (np.array([0.5, 0.16, rows // 2 + 0.5]), (70, 190, 95)),
        (np.array([cols - 0.5, 0.16, rows // 2 + 0.5]), (225, 225, 235)),
    )
    for position, color in markers:
        draw_mesh(
            image, depth_buffer, _CUBE,
            position, (0.075, 0.28, 0.075), (75, 92, 82),
            camera_position, basis, focal_length,
            projection=projection, ortho_scale=ortho_scale,
        )
        cap = position + np.array([0.0, 0.19, 0.0])
        _draw_sphere(
            image, depth_buffer, cap, (0.12, 0.035, 0.12), color,
            camera_position, basis, focal_length, projection, ortho_scale,
        )

    # Worm body is made from overlapping low-poly 3D segments.
    heading = np.asarray(player_heading, dtype=float)
    horizontal = np.array([heading[0], 0.0, heading[2]], dtype=float)
    length = np.linalg.norm(horizontal)
    if length < 1e-8:
        horizontal = np.array([1.0, 0.0, 0.0])
    else:
        horizontal /= length

    # A teal-to-lime gradient keeps the worm distinct from the grassy floor,
    # especially in the overhead follow-camera mode.
    worm_segments = [
        (0.14, (38, 133, 111)),
        (0.15, (54, 166, 119)),
        (0.16, (91, 199, 128)),
        (0.19, (164, 232, 112)),
    ]
    head_position = np.asarray(player_position, dtype=float).copy()
    for index, (radius, color) in enumerate(worm_segments):
        segment_position = head_position - horizontal * (0.16 * (3 - index))
        _draw_sphere(
            image, depth_buffer, segment_position,
            (radius, radius * 0.86, radius), color,
            camera_position, basis, focal_length, projection, ortho_scale,
        )

    # Small paired eyes give the leading segment a clear facing direction.
    side_vector = np.array([-horizontal[2], 0.0, horizontal[0]])
    eye_base = head_position + horizontal * 0.12 + np.array([0.0, 0.045, 0.0])
    for side in (-1.0, 1.0):
        eye_position = eye_base + side_vector * (0.065 * side)
        _draw_sphere(
            image, depth_buffer, eye_position, (0.040, 0.044, 0.040),
            (255, 250, 232), camera_position, basis, focal_length,
            projection, ortho_scale,
        )
        pupil_position = eye_position + horizontal * 0.026 + np.array([0.0, 0.0, 0.0])
        _draw_sphere(
            image, depth_buffer, pupil_position, (0.018, 0.022, 0.018),
            (42, 55, 52), camera_position, basis, focal_length,
            projection, ortho_scale,
        )


