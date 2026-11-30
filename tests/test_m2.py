
import unittest
import numpy as np

from graphics.transforms import (
    vector_length,
    normalize,
    dot_product,
    cross_product,
    translation,
    rotation_x,
    rotation_y,
    rotation_z,
    scale,
    transform_point,
    transform_direction,
    transform_normal,
    compose_transform
)


class TestMilestone2(unittest.TestCase):

    def test_vector_length(self):
        vector = np.array([3.0, 0.0, 4.0])

        self.assertAlmostEqual(vector_length(vector), 5.0)

    def test_normalize(self):
        vector = np.array([3.0, 0.0, 4.0])

        result = normalize(vector)

        np.testing.assert_allclose(
            result,
            [0.6, 0.0, 0.8]
        )

        self.assertAlmostEqual(vector_length(result), 1.0)

    def test_zero_vector_normalization(self):
        with self.assertRaises(ValueError):
            normalize([0.0, 0.0, 0.0])

    def test_dot_product(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])

        self.assertAlmostEqual(dot_product(a, b), 32.0)

    def test_cross_product(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])

        result = cross_product(a, b)

        np.testing.assert_allclose(
            result,
            [0.0, 0.0, 1.0]
        )

    def test_translation(self):
        matrix = translation(2.0, 3.0, 4.0)

        result = transform_point(matrix, [1.0, 1.0, 1.0])

        np.testing.assert_allclose(
            result,
            [3.0, 4.0, 5.0]
        )

    def test_rotation_y_90_degrees(self):
        matrix = rotation_y(np.pi / 2)

        result = transform_point(matrix, [1.0, 0.0, 0.0])

        np.testing.assert_allclose(
            result,
            [0.0, 0.0, -1.0],
            atol=1e-10
        )

    def test_handbook_transformation_example(self):
        matrix = (
            translation(2.0, 0.0, 3.0)
            @ rotation_y(np.pi / 2)
        )

        result = transform_point(matrix, [1.0, 0.0, 0.0])

        np.testing.assert_allclose(
            result,
            [2.0, 0.0, 2.0],
            atol=1e-10
        )

    def test_scaling(self):
        matrix = scale(2.0, 3.0, 4.0)

        result = transform_point(matrix, [1.0, 1.0, 1.0])

        np.testing.assert_allclose(
            result,
            [2.0, 3.0, 4.0]
        )

    def test_translation_does_not_change_direction(self):
        matrix = translation(10.0, 20.0, 30.0)

        result = transform_direction(matrix, [1.0, 0.0, 0.0])

        np.testing.assert_allclose(
            result,
            [1.0, 0.0, 0.0]
        )

    def test_rotation_x(self):
        matrix = rotation_x(np.pi / 2)

        result = transform_point(matrix, [0.0, 1.0, 0.0])

        np.testing.assert_allclose(
            result,
            [0.0, 0.0, 1.0],
            atol=1e-10
        )

    def test_rotation_z(self):
        matrix = rotation_z(np.pi / 2)

        result = transform_point(matrix, [1.0, 0.0, 0.0])

        np.testing.assert_allclose(
            result,
            [0.0, 1.0, 0.0],
            atol=1e-10
        )

    def test_composed_transform(self):
        matrix = compose_transform(
            position=[2.0, 0.0, 3.0],
            rotation=[0.0, np.pi / 2, 0.0],
            object_scale=[1.0, 1.0, 1.0]
        )

        result = transform_point(matrix, [1.0, 0.0, 0.0])

        np.testing.assert_allclose(
            result,
            [2.0, 0.0, 2.0],
            atol=1e-10
        )

    def test_normal_remains_perpendicular(self):
        matrix = scale(2.0, 1.0, 3.0)

        normal = transform_normal(
            matrix,
            [1.0, 1.0, 0.0]
        )

        # A transformed normal must remain normalized.
        self.assertAlmostEqual(vector_length(normal), 1.0)


if __name__ == "__main__":
    unittest.main()
