import unittest

from graphics.render_quality import calculate_render_dimensions, projection_scales


class TestM11RenderDimensions(unittest.TestCase):
    def test_fast_mode_uses_development_resolution(self):
        self.assertEqual(calculate_render_dimensions(1280, 800, "FAST"), (480, 300))

    def test_balanced_mode_is_sharper_than_fast(self):
        fast = calculate_render_dimensions(1280, 800, "FAST")
        balanced = calculate_render_dimensions(1280, 800, "BALANCED")
        self.assertGreater(balanced[0] * balanced[1], fast[0] * fast[1])

    def test_high_mode_uses_higher_sampling(self):
        self.assertEqual(calculate_render_dimensions(1280, 800, "HIGH"), (1120, 700))

    def test_native_mode_matches_window_size(self):
        self.assertEqual(calculate_render_dimensions(1280, 800, "NATIVE"), (1280, 800))

    def test_wide_resize_preserves_aspect_ratio(self):
        width, height = calculate_render_dimensions(900, 600, "BALANCED")
        self.assertAlmostEqual(width / height, 900 / 600, delta=0.01)

    def test_portrait_resize_preserves_aspect_ratio(self):
        width, height = calculate_render_dimensions(600, 900, "BALANCED")
        self.assertAlmostEqual(width / height, 600 / 900, delta=0.01)


    def test_projection_scale_preserves_framing_between_quality_modes(self):
        focal_fast, ortho_fast = projection_scales(300)
        focal_high, ortho_high = projection_scales(700)
        self.assertAlmostEqual(focal_high / focal_fast, 700 / 300)
        self.assertAlmostEqual(ortho_high / ortho_fast, 700 / 300)

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_render_dimensions(1280, 800, "ULTRA")

    def test_invalid_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_render_dimensions(0, 800, "FAST")


if __name__ == "__main__":
    unittest.main()
