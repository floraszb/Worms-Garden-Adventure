import unittest

import numpy as np

from graphics.camera import camera_basis
from graphics.follow_camera import (
    FOLLOW_PIXELS_PER_UNIT, crop_follow_view, follow_map_dimensions,
)
from physics.movement import movement_direction


class TestFollowCameraHelpers(unittest.TestCase):
    def test_map_dimensions_include_garden_margin(self):
        self.assertEqual(
            follow_map_dimensions(23, 15),
            (int((23 + 16) * FOLLOW_PIXELS_PER_UNIT),
             int((15 + 16) * FOLLOW_PIXELS_PER_UNIT)),
        )

    def test_overhead_camera_has_stable_horizontal_axes(self):
        target = np.array([11.5, 0.0, 7.5])
        eye = target + np.array([0.0, 24.0, 0.0])
        right, up, forward = camera_basis(eye, target)
        np.testing.assert_allclose(right, [1.0, 0.0, 0.0], atol=1e-8)
        np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-8)
        np.testing.assert_allclose(forward, [0.0, -1.0, 0.0], atol=1e-8)


    def test_follow_view_screen_axes_match_movement_controls(self):
        class Keys:
            K_d = 1
            K_RIGHT = 2
            K_a = 3
            K_LEFT = 4
            K_s = 5
            K_DOWN = 6
            K_w = 7
            K_UP = 8

        class Pressed:
            def __init__(self, active):
                self.active = set(active)

            def __getitem__(self, key):
                return key in self.active

        target = np.array([11.5, 0.0, 7.5])
        eye = target + np.array([0.0, 24.0, 0.0])
        right, up, _ = camera_basis(eye, target)

        up_input = Pressed({Keys.K_w})
        right_input = Pressed({Keys.K_d})
        np.testing.assert_allclose(
            movement_direction(up_input, Keys, camera_yaw=0.0), up, atol=1e-8
        )
        np.testing.assert_allclose(
            movement_direction(right_input, Keys, camera_yaw=0.0),
            right, atol=1e-8
        )

    def test_view_crop_centers_on_player_when_not_at_edge(self):
        image = np.zeros((300, 400, 3), dtype=np.uint8)
        depth = np.full((300, 400), 10.0, dtype=float)
        target = np.array([10.0, 0.0, 10.0])
        player = np.array([10.0, 0.22, 10.0])

        view_image, view_depth, view_target, origin = crop_follow_view(
            image, depth, target, player, 100, 80, 10.0
        )

        self.assertEqual(view_image.shape, (80, 100, 3))
        self.assertEqual(view_depth.shape, (80, 100))
        self.assertEqual(origin, (150, 110))
        np.testing.assert_allclose(view_target, target, atol=1e-8)

    def test_view_crop_clamps_to_map_edges(self):
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        depth = np.full((200, 300), 10.0, dtype=float)
        target = np.array([10.0, 0.0, 10.0])
        player = np.array([0.5, 0.22, 0.5])

        view_image, view_depth, view_target, origin = crop_follow_view(
            image, depth, target, player, 120, 90, 10.0
        )

        self.assertEqual(origin, (0, 110))
        self.assertEqual(view_image.shape, (90, 120, 3))
        self.assertEqual(view_depth.shape, (90, 120))
        self.assertLess(view_target[0], target[0])
        self.assertLess(view_target[2], target[2])

    def test_invalid_depth_shape_is_rejected(self):
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        depth = np.zeros((19, 30), dtype=float)
        with self.assertRaises(ValueError):
            crop_follow_view(
                image, depth, np.zeros(3), np.zeros(3), 10, 10
            )


if __name__ == "__main__":
    unittest.main()
