import unittest
import numpy as np

from graphics.camera import (
    camera_basis,
    world_to_camera,
    perspective_project,
    orthographic_project,
    clip_line_near,
)


class TestCamera(unittest.TestCase):

    def test_camera_forward_direction(self):
        right, up, forward = camera_basis(
            [0, 0, -5],
            [0, 0, 0]
        )

        np.testing.assert_allclose(
            forward,
            [0, 0, 1],
            atol=1e-7
        )

    def test_camera_space_center(self):
        point = world_to_camera(
            [0, 0, 0],
            [0, 0, -5],
            [0, 0, 0]
        )

        np.testing.assert_allclose(
            point,
            [0, 0, 5],
            atol=1e-7
        )

    def test_point_to_camera_right(self):
        point = world_to_camera(
            [1, 0, 0],
            [0, 0, -5],
            [0, 0, 0]
        )

        self.assertAlmostEqual(point[0], 1.0)

    def test_perspective_rejects_point_behind_camera(self):
        result = perspective_project(
            [0, 0, -2],
            800,
            600
        )

        self.assertIsNone(result)

    def test_orthographic_rejects_point_behind_camera(self):
        result = orthographic_project(
            [0, 0, -2],
            800,
            600
        )

        self.assertIsNone(result)

    def test_perspective_distant_object_appears_smaller(self):
        near = perspective_project(
            [1, 0, 5],
            800,
            600
        )

        far = perspective_project(
            [1, 0, 10],
            800,
            600
        )

        near_offset = abs(near[0] - 400)
        far_offset = abs(far[0] - 400)

        self.assertGreater(near_offset, far_offset)

    def test_orthographic_size_does_not_change_with_depth(self):
        near = orthographic_project(
            [1, 0, 5],
            800,
            600
        )

        far = orthographic_project(
            [1, 0, 10],
            800,
            600
        )

        self.assertAlmostEqual(near[0], far[0])

    def test_near_plane_clips_line(self):
        result = clip_line_near(
            [0, 0, 0.05],
            [1, 0, 1.0],
            near=0.1
        )

        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[0][2], 0.1)
        self.assertAlmostEqual(result[1][2], 1.0)

    def test_line_entirely_behind_near_plane(self):
        result = clip_line_near(
            [0, 0, 0.01],
            [1, 0, 0.05],
            near=0.1
        )

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()