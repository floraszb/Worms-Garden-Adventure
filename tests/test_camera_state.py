import unittest

import numpy as np

from game.state import GameSession
from graphics.camera_state import CameraSnapshot, CameraState
from graphics.maze_renderer import render_maze
from graphics.scene_renderer import render_game_objects
from physics.movement import create_player_position


class TestCameraSnapshot(unittest.TestCase):
    def test_snapshot_copies_camera_vectors(self):
        eye = np.array([4.0, 12.0, -8.0])
        target = np.array([4.0, 0.0, 7.5])
        snapshot = CameraSnapshot.create(eye, target, "perspective")

        eye[:] = 0.0
        target[:] = 0.0

        np.testing.assert_allclose(snapshot.eye, [4.0, 12.0, -8.0])
        np.testing.assert_allclose(snapshot.target, [4.0, 0.0, 7.5])
        self.assertFalse(snapshot.eye.flags.writeable)
        self.assertFalse(snapshot.target.flags.writeable)

    def test_invalid_projection_is_rejected(self):
        with self.assertRaises(ValueError):
            CameraSnapshot.create([0, 1, 0], [0, 0, 1], "fisheye")

    def test_invalid_camera_vector_is_rejected(self):
        with self.assertRaises(ValueError):
            CameraSnapshot.create([0, 1], [0, 0, 1], "perspective")

    def test_invalid_orthographic_scale_is_rejected(self):
        with self.assertRaises(ValueError):
            CameraSnapshot.create(
                [0, 1, 0], [0, 0, 1], "orthographic", ortho_scale=0
            )


class TestCameraState(unittest.TestCase):
    def setUp(self):
        self.state = CameraState()
        self.garden_eye = np.array([11.5, 16.0, -15.5])
        self.garden_target = np.array([11.5, 0.0, 7.5])
        self.state.cache_garden(
            self.garden_eye, self.garden_target, "perspective"
        )

    def test_follow_camera_does_not_overwrite_garden_camera(self):
        garden_snapshot = self.state.garden
        follow_eye = np.array([10.0, 24.0, 9.0])
        follow_target = np.array([10.0, 0.0, 9.0])

        self.state.set_presented(
            follow_eye, follow_target, "orthographic", ortho_scale=30.0
        )

        self.assertIs(self.state.garden, garden_snapshot)
        np.testing.assert_allclose(self.state.garden.eye, self.garden_eye)
        np.testing.assert_allclose(self.state.garden.target, self.garden_target)
        self.assertEqual(self.state.garden.projection, "perspective")
        self.assertEqual(self.state.presented.projection, "orthographic")
        self.assertEqual(self.state.presented.ortho_scale, 30.0)

    def test_returning_to_garden_restores_original_camera_snapshot(self):
        original_garden = self.state.garden
        self.state.set_presented(
            [10.0, 24.0, 9.0], [10.0, 0.0, 9.0],
            "orthographic", ortho_scale=30.0,
        )

        # Simulate the next frame after pressing V to leave follow mode.
        self.state.set_presented(
            self.state.garden.eye,
            self.state.garden.target,
            self.state.garden.projection,
        )

        self.assertIs(self.state.garden, original_garden)
        self.assertEqual(self.state.presented.projection, "perspective")
        np.testing.assert_allclose(
            self.state.presented.eye, [11.5, 16.0, -15.5]
        )
        np.testing.assert_allclose(
            self.state.presented.target, [11.5, 0.0, 7.5]
        )
        self.assertIsNone(self.state.presented.ortho_scale)

    def test_garden_recache_updates_both_camera_records_only_when_requested(self):
        self.state.set_presented(
            [10.0, 24.0, 9.0], [10.0, 0.0, 9.0],
            "orthographic", ortho_scale=30.0,
        )
        new_eye = np.array([15.0, 18.0, -12.0])
        self.state.cache_garden(new_eye, self.garden_target, "perspective")

        np.testing.assert_allclose(self.state.garden.eye, new_eye)
        # Updating the static garden cache does not falsify which camera
        # produced the frame that is already visible.
        self.assertEqual(self.state.presented.projection, "orthographic")
        self.assertEqual(self.state.presented.ortho_scale, 30.0)


class TestCameraStateRendererIntegration(unittest.TestCase):
    def test_garden_objects_render_with_garden_pose_after_follow_mode(self):
        game = GameSession(seed=42)
        garden_eye = np.array([11.5, 16.0, -15.5])
        garden_target = np.array([11.5, 0.0, 7.5])
        state = CameraState()
        cached_image, cached_depth = render_maze(
            game.maze,
            width=120,
            height=90,
            camera_position=garden_eye,
            target=garden_target,
            focal_length=105.0,
            projection="perspective",
            ortho_scale=5.0,
        )
        state.cache_garden(garden_eye, garden_target, "perspective")

        # Entering follow mode changes the displayed camera, not the camera
        # that produced the cached garden image.
        state.set_presented(
            [11.5, 24.0, 7.5],
            [11.5, 0.0, 7.5],
            "orthographic",
            ortho_scale=30.0,
        )
        garden_pose = state.garden

        # Simulate the first garden frame after pressing V again. It must use
        # the matching garden camera with the existing garden framebuffer.
        frame_image = cached_image.copy()
        frame_depth = cached_depth.copy()
        render_game_objects(
            frame_image,
            frame_depth,
            game,
            create_player_position(),
            np.array([1.0, 0.0, 0.0]),
            garden_pose.eye,
            garden_pose.target,
            focal_length=105.0,
            projection=garden_pose.projection,
            ortho_scale=5.0,
        )

        self.assertIs(state.garden, garden_pose)
        self.assertGreater(np.count_nonzero(frame_image != cached_image), 0)
        self.assertTrue(np.isfinite(frame_depth).any())



if __name__ == "__main__":
    unittest.main()
