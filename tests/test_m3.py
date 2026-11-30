
import unittest
import numpy as np

from graphics.mesh import (
    create_cube,
    create_ground_plane,
    transform_mesh
)

from graphics.transforms import (
    translation,
    scale
)


class TestMilestone3(unittest.TestCase):

    def test_cube_vertex_count(self):
        cube = create_cube()

        self.assertEqual(len(cube.vertices), 8)

    def test_cube_triangle_count(self):
        cube = create_cube()

        self.assertEqual(len(cube.triangles), 12)

    def test_cube_edge_count(self):
        cube = create_cube()

        self.assertEqual(len(cube.edges), 12)

    def test_cube_vertices_are_centered(self):
        cube = create_cube()

        np.testing.assert_allclose(
            cube.vertices.mean(axis=0),
            [0.0, 0.0, 0.0]
        )

    def test_cube_dimensions(self):
        cube = create_cube()

        dimensions = (
            cube.vertices.max(axis=0)
            - cube.vertices.min(axis=0)
        )

        np.testing.assert_allclose(
            dimensions,
            [1.0, 1.0, 1.0]
        )

    def test_triangle_indices_are_valid(self):
        cube = create_cube()

        self.assertTrue(np.all(cube.triangles >= 0))
        self.assertTrue(np.all(cube.triangles < 8))

    def test_ground_plane_geometry(self):
        ground = create_ground_plane(10.0, 8.0)

        self.assertEqual(len(ground.vertices), 4)
        self.assertEqual(len(ground.triangles), 2)

        # Every ground vertex must have Y = 0.
        np.testing.assert_allclose(
            ground.vertices[:, 1],
            [0.0, 0.0, 0.0, 0.0]
        )

        dimensions = (
            ground.vertices.max(axis=0)
            - ground.vertices.min(axis=0)
        )

        np.testing.assert_allclose(
            dimensions,
            [10.0, 0.0, 8.0]
        )

    def test_transform_cube(self):
        cube = create_cube()

        matrix = translation(2, 3, 4) @ scale(2, 2, 2)

        result = transform_mesh(cube, matrix)

        np.testing.assert_allclose(
            result.min(axis=0),
            [1.0, 2.0, 3.0]
        )

        np.testing.assert_allclose(
            result.max(axis=0),
            [3.0, 4.0, 5.0]
        )


if __name__ == "__main__":
    unittest.main()
