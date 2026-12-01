
import unittest
import numpy as np

from graphics.rasterizer import (
    create_frame,
    rasterize_textured_triangle,
    sample_texture_bilinear,
)


class TestTexturedRasterizer(unittest.TestCase):

    def test_bilinear_sampler_blends_neighbouring_texels(self):
        texture = np.array([
            [[0, 0, 0], [100, 100, 100]],
            [[200, 200, 200], [255, 255, 255]],
        ], dtype=np.uint8)
        sample = sample_texture_bilinear(texture, 0.5, 0.5)
        np.testing.assert_allclose(sample, [138.75, 138.75, 138.75], atol=0.01)

    def test_bilinear_sampler_wraps_at_texture_edges(self):
        texture = np.array([
            [[0, 0, 0], [100, 100, 100]],
            [[0, 0, 0], [100, 100, 100]],
        ], dtype=np.uint8)
        left = sample_texture_bilinear(texture, 0.0, 0.5)
        right = sample_texture_bilinear(texture, 1.0, 0.5)
        np.testing.assert_allclose(left, right)

    def test_triangle_draws_texture_pixels(self):
        image, depth_buffer = create_frame(64, 64)

        # A simple 2x2 texture with four distinct colors.
        texture = np.array([
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 0]]
        ], dtype=np.uint8)

        vertices = [
            (5, 5, 2),
            (55, 5, 2),
            (5, 55, 2)
        ]

        uv = [
            (0, 0),
            (1, 0),
            (0, 1)
        ]

        rasterize_textured_triangle(
            image,
            depth_buffer,
            vertices,
            uv,
            texture,
            light_intensity=1.0
        )

        # A pixel inside the triangle should have been drawn.
        self.assertTrue(np.isfinite(depth_buffer[15, 15]))

        # Its color should no longer be the background color.
        self.assertFalse(
            np.array_equal(image[15, 15], [17, 21, 32])
        )

    def test_depth_buffer_is_updated(self):
        image, depth_buffer = create_frame(64, 64)

        texture = np.full((2, 2, 3), [100, 150, 200], dtype=np.uint8)

        vertices = [
            (5, 5, 2),
            (55, 5, 2),
            (5, 55, 2)
        ]

        uv = [(0, 0), (1, 0), (0, 1)]

        rasterize_textured_triangle(
            image,
            depth_buffer,
            vertices,
            uv,
            texture
        )

        self.assertAlmostEqual(depth_buffer[15, 15], 2.0)

    def test_farther_triangle_does_not_overwrite_nearer_one(self):
        image, depth_buffer = create_frame(64, 64)

        vertices = [
            (5, 5, 2),
            (55, 5, 2),
            (5, 55, 2)
        ]

        uv = [(0, 0), (1, 0), (0, 1)]

        near_texture = np.full((2, 2, 3), [255, 0, 0], dtype=np.uint8)
        far_texture = np.full((2, 2, 3), [0, 0, 255], dtype=np.uint8)

        rasterize_textured_triangle(
            image, depth_buffer, vertices, uv,
            near_texture
        )

        rasterize_textured_triangle(
            image, depth_buffer,
            [(5, 5, 4), (55, 5, 4), (5, 55, 4)],
            uv,
            far_texture
        )

        np.testing.assert_array_equal(
            image[15, 15],
            [255, 0, 0]
        )


if __name__ == "__main__":
    unittest.main()
