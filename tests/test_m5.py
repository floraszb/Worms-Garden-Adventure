
import unittest
import numpy as np

from graphics.rasterizer import (
    barycentric,
    create_frame,
    rasterize_triangle,
    clip_triangle_near,
)


class TestRasterizer(unittest.TestCase):

    def test_barycentric_weights_sum_to_one(self):
        weights = barycentric(
            (2, 2),
            (0, 0),
            (4, 0),
            (0, 4)
        )

        self.assertIsNotNone(weights)
        self.assertAlmostEqual(sum(weights), 1.0)

    def test_point_outside_triangle(self):
        weights = barycentric(
            (8, 8),
            (0, 0),
            (4, 0),
            (0, 4)
        )

        self.assertIsNone(weights)

    def test_degenerate_triangle(self):
        weights = barycentric(
            (1, 1),
            (0, 0),
            (2, 2),
            (4, 4)
        )

        self.assertIsNone(weights)

    def test_frame_initialization(self):
        image, depth = create_frame(100, 80)

        self.assertEqual(image.shape, (80, 100, 3))
        self.assertEqual(depth.shape, (80, 100))
        self.assertTrue(np.all(np.isinf(depth)))

    def test_triangle_is_rasterized(self):
        image, depth = create_frame(100, 100)

        rasterize_triangle(
            image,
            depth,
            [
                (10, 10, 2),
                (80, 10, 2),
                (10, 80, 2)
            ],
            (255, 0, 0)
        )

        self.assertTrue(np.any(image[:, :, 0] == 255))
        self.assertTrue(np.any(np.isfinite(depth)))

    def test_closer_triangle_wins(self):
        image, depth = create_frame(100, 100)

        triangle = [
            (10, 10, 2),
            (80, 10, 2),
            (10, 80, 2)
        ]

        rasterize_triangle(
            image, depth, triangle, (255, 0, 0)
        )

        rasterize_triangle(
            image,
            depth,
            [(x, y, 5) for x, y, _ in triangle],
            (0, 0, 255)
        )

        self.assertEqual(
            tuple(image[20, 20]),
            (255, 0, 0)
        )

    def test_triangle_crossing_near_plane(self):
        triangle = [
            [-0.4, 0.0, 0.05],
            [0.4, 0.0, 0.5],
            [0.0, 0.6, 0.5]
        ]

        result = clip_triangle_near(triangle, near=0.1)

        self.assertEqual(len(result), 2)

        for clipped_triangle in result:
            for point in clipped_triangle:
                self.assertGreaterEqual(point[2], 0.1 - 1e-9)

    def test_triangle_entirely_behind_near_plane(self):
        triangle = [
            [0, 0, 0.01],
            [1, 0, 0.05],
            [0, 1, 0.02]
        ]

        result = clip_triangle_near(triangle, near=0.1)

        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
