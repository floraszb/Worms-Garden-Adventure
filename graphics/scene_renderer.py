"""Low-polygon 3D meshes for live gameplay objects."""

import math

import numpy as np

from graphics.camera import camera_basis
from graphics.mesh import (
    create_cube, create_disc, create_star_mesh, create_uv_sphere,
)
from graphics.rasterizer import clip_triangle_near, rasterize_triangle
from graphics.transforms import compose_transform


_NEAR_PLANE = 0.1
_LIGHT_DIRECTION = np.array([-0.4, 1.0, -0.3], dtype=float)
_LIGHT_DIRECTION /= np.linalg.norm(_LIGHT_DIRECTION)
# Compact low-poly meshes keep the software renderer responsive while
# preserving real 3D silhouettes at the game's on-screen object sizes.
_SPHERE = create_uv_sphere(slices=8, stacks=5)
_SMALL_SPHERE = create_uv_sphere(slices=6, stacks=4)
_DISC = create_disc(segments=12)
_CUBE = create_cube()
_STAR = create_star_mesh(points=5)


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
    height, width, _ = image.shape
    camera_position = np.asarray(camera_position, dtype=float)

    # Apply the affine transform directly to 3D arrays. This avoids building
    # homogeneous vertex/center arrays for every small animated mesh.
    linear_matrix = model_matrix[:3, :3]
    translation_vector = model_matrix[:3, 3]
    world_vertices = mesh.vertices @ linear_matrix.T + translation_vector

    # Mesh-local face normals/centers are computed once when the mesh is made.
    # The inverse-transpose normal matrix handles non-uniform object scaling.
    normal_matrix = np.linalg.inv(linear_matrix).T
    world_normals = mesh.face_normals @ normal_matrix.T
    normal_lengths = np.linalg.norm(world_normals, axis=1)
    valid_normals = normal_lengths > 1e-10
    world_normals[valid_normals] /= normal_lengths[valid_normals, None]

    world_centers = mesh.face_centers @ linear_matrix.T + translation_vector
    view_vectors = camera_position - world_centers
    front_faces = valid_normals & (np.einsum("ij,ij->i", world_normals, view_vectors) > 0.0)
    if not cull_backfaces:
        front_faces = valid_normals

    light_values = 0.40 + 0.60 * np.maximum(0.0, world_normals @ _LIGHT_DIRECTION)
    base_color = np.asarray(color, dtype=float)
    shaded_colors = np.clip(light_values[:, None] * base_color[None, :], 0, 255).astype(np.uint8)

    basis_matrix = np.vstack(basis)
    camera_vertices = (world_vertices - camera_position) @ basis_matrix.T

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


def _sphere_in_camera_view(position, radius, camera_position, basis,
                            focal_length, width, height, max_distance=None):
    """Reject whole animated object models outside the perspective frustum."""
    relative = np.asarray(position, dtype=float) - np.asarray(camera_position, dtype=float)
    right, up, forward = basis
    camera_x = float(np.dot(relative, right))
    camera_y = float(np.dot(relative, up))
    camera_z = float(np.dot(relative, forward))
    if camera_z + radius <= _NEAR_PLANE:
        return False
    if max_distance is not None and camera_z - radius > max_distance:
        return False
    visible_depth = max(_NEAR_PLANE, camera_z + radius)
    horizontal_limit = width * 0.5 / focal_length * visible_depth + radius
    vertical_limit = height * 0.5 / focal_length * visible_depth + radius
    return (
        abs(camera_x) <= horizontal_limit
        and abs(camera_y) <= vertical_limit
    )

def render_game_objects(image, depth_buffer, game, player_position,
                        player_heading, camera_position, target,
                        focal_length, projection="perspective",
                        ortho_scale=45.0, draw_player=True,
                        cull_objects=False, max_object_distance=None):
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
    image_height, image_width, _ = image.shape
    for hole in game.water_holes:
        center = hole.position.copy()
        center[1] = 0.012
        if cull_objects and not _sphere_in_camera_view(
            center, 0.34, camera_position, basis, focal_length,
            image_width, image_height, max_object_distance,
        ):
            continue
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
        if cull_objects and not _sphere_in_camera_view(
            center, 0.52, camera_position, basis, focal_length,
            image_width, image_height, max_object_distance,
        ):
            continue
        apple_color = (224, 55, 74) if apple.kind == "silver" else (255, 190, 75)
        _draw_sphere(
            image, depth_buffer, center, (0.17, 0.205, 0.16),
            apple_color, camera_position, basis, focal_length,
            projection, ortho_scale,
        )
        stem_position = center + np.array([0.0, 0.205, 0.0])
        draw_mesh(
            image, depth_buffer, _CUBE, stem_position, (0.032, 0.12, 0.032),
            (105, 68, 34), camera_position, basis, focal_length,
            projection=projection, ortho_scale=ortho_scale,
        )
        leaf_position = stem_position + np.array([0.075, 0.025, 0.0])
        draw_mesh(
            image, depth_buffer, _CUBE, leaf_position, (0.13, 0.035, 0.07),
            (91, 177, 89), camera_position, basis, focal_length,
            rotation=(0.0, 0.0, -0.22),
            projection=projection, ortho_scale=ortho_scale,
        )

        # Tiny gold star particles orbit the special apple as real 3D meshes.
        if apple.kind == "gold":
            for star_index in range(5):
                phase = (2.0 * math.pi * star_index / 5.0)
                angle = game.elapsed_time * 1.35 + phase
                orbit_radius = 0.31 + 0.025 * math.sin(
                    game.elapsed_time * 2.4 + phase
                )
                star_position = center + np.array([
                    math.cos(angle) * orbit_radius,
                    0.10 + 0.035 * math.sin(game.elapsed_time * 2.0 + phase),
                    math.sin(angle) * orbit_radius,
                ])
                star_size = 0.043 + 0.008 * (
                    0.5 + 0.5 * math.sin(game.elapsed_time * 3.2 + phase)
                )
                star_color = (255, 231, 143) if star_index % 2 == 0 else (255, 250, 211)
                draw_mesh(
                    image, depth_buffer, _STAR, star_position,
                    (star_size, star_size, star_size * 0.55), star_color,
                    camera_position, basis, focal_length,
                    rotation=(0.0, angle, 0.0),
                    projection=projection, ortho_scale=ortho_scale,
                    cull_backfaces=False,
                )

    # Birds: rounded bodies, heads, and animated 3D wing meshes.
    for bird in game.birds:
        heading = bird.heading()
        center = bird.position.copy()
        if cull_objects and not _sphere_in_camera_view(
            center, 0.48, camera_position, basis, focal_length,
            image_width, image_height, max_object_distance,
        ):
            continue
        _draw_sphere(
            image, depth_buffer, center, (0.22, 0.105, 0.15),
            (104, 116, 153), camera_position, basis, focal_length,
            projection, ortho_scale, rotation=(0.0, heading, 0.0),
        )
        wing_angle = bird.wing_angle(game.elapsed_time)
        for side in (-1.0, 1.0):
            wing_position = center + np.array([side * 0.16, 0.025, -0.015])
            draw_mesh(
                image, depth_buffer, _CUBE, wing_position, (0.36, 0.07, 0.21),
                (180, 145, 199), camera_position, basis, focal_length,
                rotation=(0.0, heading, side * wing_angle),
                projection=projection, ortho_scale=ortho_scale,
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
        draw_mesh(
            image, depth_buffer, _SMALL_SPHERE, cap, (0.12, 0.035, 0.12), color,
            camera_position, basis, focal_length,
            projection=projection, ortho_scale=ortho_scale,
        )

    if draw_player:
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
            draw_mesh(
                image, depth_buffer, _SMALL_SPHERE, eye_position, (0.040, 0.044, 0.040),
                (255, 250, 232), camera_position, basis, focal_length,
                projection=projection, ortho_scale=ortho_scale,
            )
            pupil_position = eye_position + horizontal * 0.026 + np.array([0.0, 0.0, 0.0])
            _draw_sphere(
                image, depth_buffer, pupil_position, (0.018, 0.022, 0.018),
                (42, 55, 52), camera_position, basis, focal_length,
                projection, ortho_scale,
            )


