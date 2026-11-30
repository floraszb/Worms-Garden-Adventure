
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
