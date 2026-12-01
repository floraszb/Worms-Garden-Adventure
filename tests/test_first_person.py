import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from graphics.camera import camera_basis
from graphics.maze_renderer import render_maze, wall_intersects_view
from graphics.scene_renderer import render_game_objects
from game.state import GameSession
from physics.movement import create_player_position
from graphics.first_person import (
    first_person_camera_pose,
    first_person_focal_length,
    heading_from_yaw,
    heading_to_open_passage,
    next_view_mode,
    yaw_from_heading,
)


class TestFirstPersonCamera(unittest.TestCase):
    def test_view_mode_cycles_through_three_views(self):
        self.assertEqual(next_view_mode("GARDEN"), "FOLLOW")
        self.assertEqual(next_view_mode("FOLLOW"), "FIRST_PERSON")
        self.assertEqual(next_view_mode("FIRST_PERSON"), "GARDEN")

    def test_unknown_view_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            next_view_mode("ISOMETRIC")

    def test_yaw_and_heading_are_inverse(self):
        for yaw in (-math.pi, -math.pi / 2, 0.0, math.pi / 3, math.pi):
            heading = heading_from_yaw(yaw)
            restored = heading_from_yaw(yaw_from_heading(heading))
            np.testing.assert_allclose(restored, heading, atol=1e-8)

    def test_camera_is_at_worm_eye_height_and_faces_heading(self):
        position = np.array([3.5, 0.22, 6.5])
        heading = np.array([1.0, 0.0, 0.0])
        eye, target = first_person_camera_pose(position, heading)
        np.testing.assert_allclose(eye, [3.5, 0.40, 6.5])
        np.testing.assert_allclose(target - eye, [2.2, 0.0, 0.0])

    def test_camera_pose_normalizes_heading(self):
        eye, target = first_person_camera_pose(
            [1.0, 0.2, 2.0], [4.0, 8.0, 0.0]
        )
        np.testing.assert_allclose(target - eye, [2.2, 0.0, 0.0], atol=1e-8)

    def test_camera_can_pitch_down_to_show_ground_hazards(self):
        eye, target = first_person_camera_pose(
            [1.0, 0.22, 2.0], [1.0, 0.0, 0.0], look_down=0.30
        )
        self.assertAlmostEqual(eye[1] - target[1], 0.30)
        self.assertAlmostEqual(target[0] - eye[0], 2.2)
        self.assertAlmostEqual(target[2] - eye[2], 0.0)

    def test_camera_rejects_negative_look_down(self):
        with self.assertRaises(ValueError):
            first_person_camera_pose(
                [1.0, 0.22, 2.0], [1.0, 0.0, 0.0], look_down=-0.1
            )

    def test_first_person_fov_has_valid_pixel_focal_length(self):
        self.assertAlmostEqual(first_person_focal_length(400), 275.2764, delta=0.01)
        with self.assertRaises(ValueError):
            first_person_focal_length(0)
        with self.assertRaises(ValueError):
            first_person_focal_length(400, 180)

    def test_spawn_heading_is_aligned_to_an_open_passage(self):
        maze = [[{"walls": {"N": False, "E": True, "S": True, "W": True}}]]
        heading = heading_to_open_passage(
            maze, [0.5, 0.22, 0.5], [1.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(heading, [0.0, 0.0, -1.0])

    def test_open_passage_closest_to_preferred_heading_is_selected(self):
        maze = [[{"walls": {"N": False, "E": False, "S": True, "W": True}}]]
        heading = heading_to_open_passage(
            maze, [0.5, 0.22, 0.5], [0.8, 0.0, -0.2]
        )
        np.testing.assert_allclose(heading, [1.0, 0.0, 0.0])

    def test_fast_first_person_maze_path_renders_depth_without_loading_textures(self):
        game = GameSession(seed=42)
        player = create_player_position()
        heading = heading_to_open_passage(game.maze, player, [1.0, 0.0, 0.0])
        eye, target = first_person_camera_pose(player, heading)
        focal = first_person_focal_length(72)
        with patch("graphics.maze_renderer.load_texture", side_effect=AssertionError):
            image, depth = render_maze(
                game.maze,
                width=99,
                height=72,
                camera_position=eye,
                target=target,
                focal_length=focal,
                include_landscape=False,
                include_clouds=False,
                wall_boxes=game.wall_boxes,
                frustum_cull=True,
                max_view_distance=5.0,
                fast_mode=True,
            )
        self.assertEqual(image.shape, (72, 99, 3))
        self.assertTrue(np.isfinite(depth).any())
        self.assertGreater(np.unique(image.reshape(-1, 3), axis=0).shape[0], 3)

    def test_first_person_renders_a_water_puddle_in_front_of_the_worm(self):
        player = np.array([0.5, 0.22, 1.5], dtype=float)
        heading = np.array([1.0, 0.0, 0.0], dtype=float)
        eye, target = first_person_camera_pose(
            player, heading, look_down=0.30
        )
        game = SimpleNamespace(
            water_holes=[SimpleNamespace(position=np.array([2.5, 0.0, 1.5]))],
            apples=[],
            birds=[],
            maze=[[{"walls": {"N": True, "E": True, "S": True, "W": True}}]],
            elapsed_time=0.0,
        )
        image = np.zeros((80, 120, 3), dtype=np.uint8)
        depth = np.full((80, 120), np.inf, dtype=float)
        render_game_objects(
            image,
            depth,
            game,
            player,
            heading,
            eye,
            target,
            first_person_focal_length(80),
            draw_player=False,
            cull_objects=True,
            max_object_distance=5.0,
        )
        # The 3D puddle's turquoise outer disc and blue center must both
        # contribute visible pixels to the first-person framebuffer.
        turquoise_pixels = (
            (image[:, :, 1] > image[:, :, 0])
            & (image[:, :, 2] > image[:, :, 0])
        )
        self.assertGreater(int(np.count_nonzero(turquoise_pixels)), 0)
        self.assertGreater(float(np.min(depth)), 0.0)

    def test_wall_in_front_of_camera_passes_frustum_culling(self):
        eye = np.array([0.0, 0.4, 0.0])
        target = np.array([0.0, 0.4, -1.0])
        basis = camera_basis(eye, target)
        wall = {"center": np.array([0.0, 0.4, -3.0]),
                "size": np.array([1.0, 0.75, 0.16])}
        self.assertTrue(
            wall_intersects_view(wall, eye, basis, 550, 400, 275.0,
                                 max_view_distance=20.0)
        )

    def test_wall_behind_camera_is_culled(self):
        eye = np.array([0.0, 0.4, 0.0])
        target = np.array([0.0, 0.4, -1.0])
        basis = camera_basis(eye, target)
        wall = {"center": np.array([0.0, 0.4, 3.0]),
                "size": np.array([1.0, 0.75, 0.16])}
        self.assertFalse(
            wall_intersects_view(wall, eye, basis, 550, 400, 275.0)
        )

    def test_wall_outside_horizontal_fov_is_culled(self):
        eye = np.array([0.0, 0.4, 0.0])
        target = np.array([0.0, 0.4, -1.0])
        basis = camera_basis(eye, target)
        wall = {"center": np.array([12.0, 0.4, -3.0]),
                "size": np.array([1.0, 0.75, 0.16])}
        self.assertFalse(
            wall_intersects_view(wall, eye, basis, 550, 400, 275.0)
        )

    def test_wall_beyond_optional_view_distance_is_culled(self):
        eye = np.array([0.0, 0.4, 0.0])
        target = np.array([0.0, 0.4, -1.0])
        basis = camera_basis(eye, target)
        wall = {"center": np.array([0.0, 0.4, -30.0]),
                "size": np.array([1.0, 0.75, 0.16])}
        self.assertFalse(
            wall_intersects_view(wall, eye, basis, 550, 400, 275.0,
                                 max_view_distance=20.0)
        )

    def test_invalid_heading_is_rejected(self):
        with self.assertRaises(ValueError):
            yaw_from_heading([0.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            first_person_camera_pose([0, 0, 0], [0, 1, 0])
        with self.assertRaises(ValueError):
            heading_to_open_passage([], [0, 0, 0], [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
