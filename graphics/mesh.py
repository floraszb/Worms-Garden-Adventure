
import numpy as np


class Mesh:
    """
    Stores the geometry of a 3D object.

    vertices: 3D corner positions
    triangles: groups of three vertex indices
    edges: pairs of vertex indices for wireframe drawing
    """

    def __init__(self, vertices, triangles, edges):
        self.vertices = np.asarray(vertices, dtype=float)
        self.triangles = np.asarray(triangles, dtype=int)
        self.edges = np.asarray(edges, dtype=int)

        if self.triangles.size:
            triangle_vertices = self.vertices[self.triangles]
            edge_a = triangle_vertices[:, 1] - triangle_vertices[:, 0]
            edge_b = triangle_vertices[:, 2] - triangle_vertices[:, 0]
            normals = np.cross(edge_a, edge_b)
            lengths = np.linalg.norm(normals, axis=1)
            valid = lengths > 1e-10
            normals[valid] /= lengths[valid, None]
            normals[~valid] = 0.0
            self.face_normals = normals
            self.face_centers = np.mean(triangle_vertices, axis=1)
        else:
            self.face_normals = np.empty((0, 3), dtype=float)
            self.face_centers = np.empty((0, 3), dtype=float)


def create_cube():
    """
    Create a cube centered at the local origin.

    Each dimension has a length of 1 world unit.
    """

    vertices = [
        [-0.5, -0.5, -0.5],  # 0
        [ 0.5, -0.5, -0.5],  # 1
        [ 0.5,  0.5, -0.5],  # 2
        [-0.5,  0.5, -0.5],  # 3
        [-0.5, -0.5,  0.5],  # 4
        [ 0.5, -0.5,  0.5],  # 5
        [ 0.5,  0.5,  0.5],  # 6
        [-0.5,  0.5,  0.5]   # 7
    ]

    triangles = [
        # Front face (-Z)
        (0, 2, 1),
        (0, 3, 2),

        # Back face (+Z)
        (4, 5, 6),
        (4, 6, 7),

        # Left face (-X)
        (0, 4, 7),
        (0, 7, 3),

        # Right face (+X)
        (1, 2, 6),
        (1, 6, 5),

        # Bottom face (-Y)
        (0, 1, 5),
        (0, 5, 4),

        # Top face (+Y)
        (3, 7, 6),
        (3, 6, 2)
    ]

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    return Mesh(vertices, triangles, edges)


def create_ground_plane(width=10.0, depth=10.0):
    """
    Create a rectangular ground plane centered at the origin.

    Its surface lies on Y = 0.
    """

    half_width = width / 2
    half_depth = depth / 2

    vertices = [
        [-half_width, 0.0, -half_depth],
        [ half_width, 0.0, -half_depth],
        [ half_width, 0.0,  half_depth],
        [-half_width, 0.0,  half_depth]
    ]

    triangles = [
        (0, 2, 1),
        (0, 3, 2)
    ]

    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0)
    ]

    return Mesh(vertices, triangles, edges)


def transform_mesh(mesh, model_matrix):
    """
    Transform every vertex from local space into world space.
    """

    homogeneous_vertices = np.column_stack((
        mesh.vertices,
        np.ones(len(mesh.vertices))
    ))

    transformed = (model_matrix @ homogeneous_vertices.T).T

    return transformed[:, :3]


def create_uv_sphere(slices=8, stacks=5):
    """Create a low-polygon unit sphere centered at the local origin.

    The sphere has outward-facing triangles and is intended for simple
    animated game objects such as the worm, apples, and birds.
    """
    if slices < 3:
        raise ValueError("A sphere needs at least 3 longitude slices.")
    if stacks < 2:
        raise ValueError("A sphere needs at least 2 latitude stacks.")

    vertices = [[0.0, 1.0, 0.0]]
    rings = []

    for stack in range(1, stacks):
        phi = np.pi * stack / stacks
        ring = []
        for slice_index in range(slices):
            theta = 2.0 * np.pi * slice_index / slices
            ring.append(len(vertices))
            vertices.append([
                float(np.sin(phi) * np.cos(theta)),
                float(np.cos(phi)),
                float(np.sin(phi) * np.sin(theta)),
            ])
        rings.append(ring)

    bottom_index = len(vertices)
    vertices.append([0.0, -1.0, 0.0])
    triangles = []

    # Top cap: reverse order gives outward-facing normals.
    first_ring = rings[0]
    for index in range(slices):
        following = (index + 1) % slices
        triangles.append((0, first_ring[following], first_ring[index]))

    # Connect adjacent latitude rings.
    for ring_index in range(len(rings) - 1):
        upper = rings[ring_index]
        lower = rings[ring_index + 1]
        for index in range(slices):
            following = (index + 1) % slices
            a = upper[index]
            b = lower[index]
            c = lower[following]
            d = upper[following]
            triangles.append((a, c, b))
            triangles.append((a, d, c))

    # Bottom cap.
    last_ring = rings[-1]
    for index in range(slices):
        following = (index + 1) % slices
        triangles.append((last_ring[index], last_ring[following], bottom_index))

    edges = set()
    for triangle in triangles:
        for start, end in ((triangle[0], triangle[1]),
                           (triangle[1], triangle[2]),
                           (triangle[2], triangle[0])):
            edges.add(tuple(sorted((start, end))))

    return Mesh(vertices, triangles, sorted(edges))


def create_disc(segments=8):
    """Create a unit-radius flat disc on the local X/Z plane, facing +Y."""
    if segments < 3:
        raise ValueError("A disc needs at least 3 boundary segments.")

    vertices = [[0.0, 0.0, 0.0]]
    for index in range(segments):
        angle = 2.0 * np.pi * index / segments
        vertices.append([float(np.cos(angle)), 0.0, float(np.sin(angle))])

    triangles = []
    for index in range(segments):
        current = index + 1
        following = (index + 1) % segments + 1
        triangles.append((0, following, current))

    edges = [(index + 1, (index + 1) % segments + 1) for index in range(segments)]
    edges.extend((0, index + 1) for index in range(segments))
    return Mesh(vertices, triangles, edges)


def create_star_mesh(points=5, outer_radius=1.0, inner_radius=0.45, thickness=0.12):
    """Create a low-poly, double-sided 3D star-shaped mesh.

    The star silhouette is a real world-space mesh, not a camera-facing
    billboard. Two shallow pyramidal faces give it a little 3D volume.
    """
    if points < 3:
        raise ValueError("A star needs at least 3 points.")
    if outer_radius <= 0 or inner_radius <= 0 or thickness <= 0:
        raise ValueError("Star dimensions must be positive.")
    if inner_radius >= outer_radius:
        raise ValueError("Inner radius must be smaller than outer radius.")

    outline = []
    for index in range(points * 2):
        angle = np.pi / 2.0 + index * np.pi / points
        radius = outer_radius if index % 2 == 0 else inner_radius
        outline.append([
            float(np.cos(angle) * radius),
            float(np.sin(angle) * radius),
            0.0,
        ])

    front_apex = len(outline)
    back_apex = front_apex + 1
    vertices = outline + [
        [0.0, 0.0, float(thickness)],
        [0.0, 0.0, -float(thickness)],
    ]

    triangles = []
    for index in range(len(outline)):
        following = (index + 1) % len(outline)
        triangles.append((front_apex, index, following))
        triangles.append((back_apex, following, index))

    edges = [
        (index, (index + 1) % len(outline))
        for index in range(len(outline))
    ]
    return Mesh(vertices, triangles, edges)
