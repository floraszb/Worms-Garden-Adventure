"""Deterministic low-poly scenery surrounding the enchanted maze.

All landscape meshes are procedural: the project does not depend on external
3D models or downloaded art assets.
"""

import math
import random

import numpy as np

from graphics.mesh import Mesh, create_uv_sphere
from graphics.scene_renderer import draw_mesh


# Small reusable meshes.  Merging the components keeps the scenery draw-call
# count modest for the CPU rasterizer.
_SPHERE = create_uv_sphere(slices=10, stacks=6)


def _cone_mesh(sides=10):
    """Create an outward-facing cone, centered on its vertical axis."""
    vertices = []
    for index in range(sides):
        angle = 2.0 * math.pi * index / sides
        vertices.append([math.cos(angle), -0.5, math.sin(angle)])
    apex = len(vertices)
    vertices.append([0.0, 0.5, 0.0])
    base_center = len(vertices)
    vertices.append([0.0, -0.5, 0.0])

    triangles = []
    for index in range(sides):
        following = (index + 1) % sides
        triangles.append((index, apex, following))
        triangles.append((base_center, index, following))

    edges = set()
    for triangle in triangles:
        edges.add(tuple(sorted((triangle[0], triangle[1]))))
        edges.add(tuple(sorted((triangle[1], triangle[2]))))
        edges.add(tuple(sorted((triangle[2], triangle[0]))))
    return Mesh(vertices, triangles, sorted(edges))


def _cylinder_mesh(sides=10):
    """Create a centered, outward-facing low-poly cylinder."""
    vertices = []
    for y in (-0.5, 0.5):
        for index in range(sides):
            angle = 2.0 * math.pi * index / sides
            vertices.append([math.cos(angle), y, math.sin(angle)])
    bottom_center = len(vertices)
    vertices.append([0.0, -0.5, 0.0])
    top_center = len(vertices)
    vertices.append([0.0, 0.5, 0.0])

    triangles = []
    for index in range(sides):
        following = (index + 1) % sides
        top_i = sides + index
        top_next = sides + following
        triangles.append((index, top_i, top_next))
        triangles.append((index, top_next, following))
        triangles.append((bottom_center, following, index))
        triangles.append((top_center, top_i, top_next))

    edges = []
    for triangle in triangles:
        edges.extend(((triangle[0], triangle[1]),
                      (triangle[1], triangle[2]),
                      (triangle[2], triangle[0])))
    return Mesh(vertices, triangles, sorted({tuple(sorted(edge)) for edge in edges}))


def _merge_meshes(parts):
    """Merge (mesh, scale, offset) components into one local-space mesh."""
    vertices = []
    triangles = []
    for mesh, scale, offset in parts:
        scale = np.asarray(scale, dtype=float)
        offset = np.asarray(offset, dtype=float)
        start = len(vertices)
        transformed = mesh.vertices * scale[None, :] + offset[None, :]
        vertices.extend(transformed.tolist())
        triangles.extend((mesh.triangles + start).tolist())

    edges = set()
    for triangle in triangles:
        edges.add(tuple(sorted((triangle[0], triangle[1]))))
        edges.add(tuple(sorted((triangle[1], triangle[2]))))
        edges.add(tuple(sorted((triangle[2], triangle[0]))))
    return Mesh(vertices, triangles, sorted(edges))


_CONE = _cone_mesh(10)
_CYLINDER = _cylinder_mesh(10)

# Tree crowns: a broad lower tier and a smaller upper tier, merged into one mesh.
_FIR_CROWN = _merge_meshes([
    (_CONE, (1.0, 0.80, 1.0), (0.0, -0.16, 0.0)),
    (_CONE, (0.72, 0.78, 0.72), (0.0, 0.30, 0.0)),
])

_BROAD_CROWN = _merge_meshes([
    (_SPHERE, (0.76, 0.70, 0.76), (-0.30, -0.02, 0.0)),
    (_SPHERE, (0.76, 0.70, 0.76), (0.30, -0.02, 0.0)),
    (_SPHERE, (0.78, 0.76, 0.78), (0.0, 0.28, 0.0)),
])

_BUSH = _merge_meshes([
    (_SPHERE, (0.75, 0.75, 0.75), (-0.34, 0.0, 0.0)),
    (_SPHERE, (0.78, 0.82, 0.78), (0.30, 0.02, 0.0)),
    (_SPHERE, (0.68, 0.70, 0.68), (0.0, 0.18, 0.32)),
])

_ROCK_CLUSTER = _merge_meshes([
    (_SPHERE, (0.75, 0.44, 0.60), (-0.27, 0.0, 0.0)),
    (_SPHERE, (0.65, 0.52, 0.62), (0.27, 0.02, 0.0)),
])

# Four small flower heads with matching stems.  Petals and centers use separate
# merged meshes so each flower cluster needs only three draw calls.
_flower_centers = [(-0.25, 0.34, -0.12), (0.15, 0.38, 0.10), (0.34, 0.31, -0.20), (-0.10, 0.30, 0.28)]
_stem_parts = []
_petal_parts = []
_center_parts = []
for fx, fy, fz in _flower_centers:
    _stem_parts.append((_CYLINDER, (0.045, 0.34, 0.045), (fx, fy * 0.48, fz)))
    for dx, dz in ((-0.065, 0.0), (0.065, 0.0), (0.0, -0.065), (0.0, 0.065)):
        _petal_parts.append((_SPHERE, (0.075, 0.045, 0.075), (fx + dx, fy, fz + dz)))
    _center_parts.append((_SPHERE, (0.046, 0.046, 0.046), (fx, fy + 0.008, fz)))
_FLOWER_STEMS = _merge_meshes(_stem_parts)
_FLOWER_PETALS = _merge_meshes(_petal_parts)
_FLOWER_CENTERS = _merge_meshes(_center_parts)

_MUSHROOM_STEMS = _merge_meshes([
    (_CYLINDER, (0.11, 0.38, 0.11), (-0.20, 0.18, 0.0)),
    (_CYLINDER, (0.09, 0.30, 0.09), (0.19, 0.14, 0.09)),
])
_MUSHROOM_CAPS = _merge_meshes([
    (_SPHERE, (0.24, 0.14, 0.24), (-0.20, 0.40, 0.0)),
    (_SPHERE, (0.20, 0.12, 0.20), (0.19, 0.31, 0.09)),
])

_CRYSTALS = _merge_meshes([
    (_CONE, (0.34, 1.10, 0.34), (-0.12, 0.55, 0.0)),
    (_CONE, (0.22, 0.75, 0.22), (0.18, 0.38, 0.12)),
])


TREE_TRUNK_COLOR = (126, 83, 61)
TREE_CROWN_COLORS = (
    (62, 139, 94),
    (77, 157, 107),
    (58, 135, 132),
    (91, 151, 105),
)
BUSH_COLORS = ((55, 137, 83), (72, 154, 97), (69, 139, 127))
FLOWER_COLORS = ((242, 151, 190), (177, 157, 230), (250, 214, 125), (244, 235, 222))
MUSHROOM_COLORS = ((207, 102, 137), (144, 116, 194), (221, 163, 91))
CRYSTAL_COLORS = ((139, 180, 236), (185, 144, 220), (120, 209, 195))


def _edge_position(rng, side, index, count, cols, rows, distance):
    """Place an item on one of the four outside garden strips."""
    extent = cols if side in (0, 1) else rows
    fraction = (index + 0.5 + rng.uniform(-0.28, 0.28)) / max(1, count)
    along = -0.6 + fraction * (extent + 1.2)
    if side == 0:      # north / negative Z
        return (along, 0.0, -distance)
    if side == 1:      # south / positive Z
        return (along, 0.0, rows + distance)
    if side == 2:      # west / negative X
        return (-distance, 0.0, along)
    return (cols + distance, 0.0, along)


def generate_landscape_layout(cols, rows, seed=20261130):
    """Return a repeatable decorative layout, with every prop outside the maze."""
    if cols <= 0 or rows <= 0:
        raise ValueError("Landscape dimensions must be positive.")

    rng = random.Random(seed)
    props = []

    specifications = (
        ("tree", 12, 1.70, 4.0),
        ("bush", 12, 1.35, 2.9),
        ("flower", 16, 1.25, 2.55),
        ("mushroom", 8, 1.45, 2.9),
        ("crystal", 4, 2.0, 3.5),
        ("rock", 8, 1.35, 2.8),
    )

    for kind, total, near, far in specifications:
        per_side = total // 4
        for index in range(total):
            side = index % 4
            side_index = index // 4
            distance = rng.uniform(near, far)
            position = _edge_position(
                rng, side, side_index, per_side, cols, rows, distance
            )
            props.append({
                "kind": kind,
                "position": position,
                "scale": rng.uniform(0.82, 1.18),
                "variant": rng.randrange(4),
                "yaw": rng.uniform(0.0, 2.0 * math.pi),
            })

    return props


def render_landscape(image, depth_buffer, cols, rows, camera_position, target,
                     focal_length, projection="perspective", ortho_scale=45.0,
                     seed=20261130):
    """Render a deterministic fairytale garden around the outer maze walls."""
    from graphics.camera import camera_basis

    basis = camera_basis(camera_position, target)
    props = generate_landscape_layout(cols, rows, seed=seed)

    for prop in props:
        kind = prop["kind"]
        x, _, z = prop["position"]
        scale = prop["scale"]
        position = np.array([x, 0.0, z], dtype=float)
        yaw = prop["yaw"]

        # Cheap view-frustum rejection avoids transforming every triangle of
        # trees and props that are entirely outside the current view.
        relative = position - np.asarray(camera_position, dtype=float)
        camera_x = float(np.dot(relative, basis[0]))
        camera_y = float(np.dot(relative, basis[1]))
        camera_z = float(np.dot(relative, basis[2]))
        bound = 1.8 * scale if kind == "tree" else 0.85 * scale
        if camera_z + bound <= 0.1:
            continue
        height, width, _ = image.shape
        if projection == "perspective":
            closest_depth = max(0.1, camera_z - bound)
            pixel_radius = focal_length * bound / closest_depth
            pixel_x = width * 0.5 + focal_length * camera_x / max(camera_z, 0.1)
            pixel_y = height * 0.5 - focal_length * camera_y / max(camera_z, 0.1)
        else:
            pixel_radius = ortho_scale * bound
            pixel_x = width * 0.5 + ortho_scale * camera_x
            pixel_y = height * 0.5 - ortho_scale * camera_y
        if (pixel_x + pixel_radius < 0 or pixel_x - pixel_radius >= width
                or pixel_y + pixel_radius < 0 or pixel_y - pixel_radius >= height):
            continue

        if kind == "tree":
            crown_mesh = _FIR_CROWN if prop["variant"] == 0 else _BROAD_CROWN
            crown_color = TREE_CROWN_COLORS[prop["variant"]]
            draw_mesh(
                image, depth_buffer, _CYLINDER,
                position + np.array([0.0, 0.48 * scale, 0.0]),
                (0.19 * scale, 0.98 * scale, 0.19 * scale),
                TREE_TRUNK_COLOR, camera_position, basis, focal_length,
                rotation=(0.0, yaw, 0.0), projection=projection,
                ortho_scale=ortho_scale,
            )
            draw_mesh(
                image, depth_buffer, crown_mesh,
                position + np.array([0.0, 1.55 * scale, 0.0]),
                (1.0 * scale, 1.20 * scale, 1.0 * scale),
                crown_color, camera_position, basis, focal_length,
                rotation=(0.0, yaw, 0.0), projection=projection,
                ortho_scale=ortho_scale,
            )

        elif kind == "bush":
            draw_mesh(
                image, depth_buffer, _BUSH,
                position + np.array([0.0, 0.46 * scale, 0.0]),
                (0.56 * scale, 0.54 * scale, 0.56 * scale),
                BUSH_COLORS[prop["variant"] % len(BUSH_COLORS)],
                camera_position, basis, focal_length,
                rotation=(0.0, yaw, 0.0), projection=projection,
                ortho_scale=ortho_scale,
            )

        elif kind == "flower":
            flower_scale = 0.72 * scale
            draw_mesh(
                image, depth_buffer, _FLOWER_STEMS,
                position, (flower_scale, flower_scale, flower_scale),
                (74, 145, 85), camera_position, basis, focal_length,
                projection=projection, ortho_scale=ortho_scale,
            )
            draw_mesh(
                image, depth_buffer, _FLOWER_PETALS,
                position, (flower_scale, flower_scale, flower_scale),
                FLOWER_COLORS[prop["variant"]], camera_position, basis,
                focal_length, projection=projection, ortho_scale=ortho_scale,
            )
            draw_mesh(
                image, depth_buffer, _FLOWER_CENTERS,
                position, (flower_scale, flower_scale, flower_scale),
                (255, 218, 112), camera_position, basis, focal_length,
                projection=projection, ortho_scale=ortho_scale,
            )

        elif kind == "mushroom":
            mushroom_scale = 0.88 * scale
            draw_mesh(
                image, depth_buffer, _MUSHROOM_STEMS,
                position, (mushroom_scale, mushroom_scale, mushroom_scale),
                (239, 226, 205), camera_position, basis, focal_length,
                projection=projection, ortho_scale=ortho_scale,
            )
            draw_mesh(
                image, depth_buffer, _MUSHROOM_CAPS,
                position, (mushroom_scale, mushroom_scale, mushroom_scale),
                MUSHROOM_COLORS[prop["variant"] % len(MUSHROOM_COLORS)],
                camera_position, basis, focal_length,
                projection=projection, ortho_scale=ortho_scale,
            )

        elif kind == "crystal":
            crystal_scale = 0.85 * scale
            draw_mesh(
                image, depth_buffer, _CRYSTALS,
                position + np.array([0.0, 0.02, 0.0]),
                (crystal_scale, crystal_scale, crystal_scale),
                CRYSTAL_COLORS[prop["variant"] % len(CRYSTAL_COLORS)],
                camera_position, basis, focal_length,
                rotation=(0.0, yaw, 0.0), projection=projection,
                ortho_scale=ortho_scale,
            )

        elif kind == "rock":
            draw_mesh(
                image, depth_buffer, _ROCK_CLUSTER,
                position + np.array([0.0, 0.23 * scale, 0.0]),
                (0.42 * scale, 0.40 * scale, 0.42 * scale),
                (139, 139, 159), camera_position, basis, focal_length,
                rotation=(0.0, yaw, 0.0), projection=projection,
                ortho_scale=ortho_scale,
            )

    return len(props)
