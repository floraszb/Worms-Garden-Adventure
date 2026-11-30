
import unittest
import numpy as np

from graphics.materials import (
    calculate_face_normal,
    calculate_lighting,
    apply_lighting,
    face_color
)

from graphics.textures import (
    sample_texture,
    perspective_correct_uv
)


class TestLighting(unittest.TestCase):

    def test_upward_normal(self):
        normal = calculate_face_normal(
            np.array([0, 0, 0]),
            np.array([1, 0, 0]),
            np.array([0, 0, 1])
        )

        np.testing.assert_allclose(
            normal,
            [0, -1, 0]
        )

    def test_ambient_only(self):
        intensity = calculate_lighting(
            [0, 1, 0],
            [0, -1, 0]
        )

        self.assertAlmostEqual(intensity, 0.25)

    def test_full_diffuse(self):
        intensity = calculate_lighting(
            [0, 1, 0],
            [0, 1, 0]
        )

        self.assertAlmostEqual(intensity, 1.0)

    def test_example_from_handbook(self):
        intensity = calculate_lighting(
            [0, 1, 0],
            [0.8, 0.6, 0]
        )

        self.assertAlmostEqual(intensity, 0.70)

    def test_lighting_does_not_exceed_white(self):
        result = apply_lighting(
            (255, 255, 255),
            1.5
        )

        self.assertEqual(result, (255, 255, 255))


class TestTextures(unittest.TestCase):

    def test_texture_sampling(self):
        texture = np.zeros((2, 2, 3), dtype=np.uint8)

        texture[0, 0] = [255, 0, 0]
        texture[0, 1] = [0, 255, 0]
        texture[1, 0] = [0, 0, 255]
        texture[1, 1] = [255, 255, 0]

        result = sample_texture(texture, 0.1, 0.1)

        np.testing.assert_array_equal(
            result,
            [255, 0, 0]
        )

    def test_texture_coordinates_repeat(self):
        texture = np.zeros((2, 2, 3), dtype=np.uint8)
        texture[0, 0] = [255, 0, 0]

        first = sample_texture(texture, 0.1, 0.1)
        second = sample_texture(texture, 1.1, 1.1)

        np.testing.assert_array_equal(first, second)

    def test_perspective_uv_interpolation(self):
        weights = (0.5, 0.25, 0.25)

        depths = (2.0, 4.0, 4.0)

        uvs = [
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0)
        ]

        u, v = perspective_correct_uv(
            weights,
            depths,
            uvs
        )

        self.assertAlmostEqual(u, 1 / 6)
        self.assertAlmostEqual(v, 1 / 6)


if __name__ == "__main__":
    unittest.main()
