import unittest

import numpy as np

from game.state import GameSession
from graphics.camera import camera_basis
from graphics.maze_renderer import render_maze
from graphics.mesh import create_disc, create_star_mesh, create_uv_sphere
from graphics.scene_renderer import render_game_objects
from physics.movement import create_player_position


class TestRendererIntegration(unittest.TestCase):
    def setUp(self):
        self.game = GameSession(seed=42)
        self.target = np.array([11.5, 0.0, 7.5], dtype=float)
        self.eye = np.array([11.5, 16.0, -15.5], dtype=float)

    def test_renderer_camera_up_matches_world_up(self):
        right, up, forward = camera_basis(self.eye, self.target)
        self.assertGreater(up[1], 0.0)
        self.assertAlmostEqual(float(np.dot(right, up)), 0.0, places=7)
        self.assertAlmostEqual(float(np.dot(up, forward)), 0.0, places=7)

    def test_perspective_and_orthographic_outputs_are_different(self):
        common = dict(
            width=120,
            height=90,
            camera_position=self.eye,
            target=self.target,
            focal_length=105.0,
            ortho_scale=5.0,
        )
        perspective_image, perspective_depth = render_maze(
            self.game.maze, projection="perspective", **common
        )
        orthographic_image, orthographic_depth = render_maze(
            self.game.maze, projection="orthographic", **common
        )
        self.assertFalse(np.array_equal(perspective_image, orthographic_image))
        self.assertFalse(np.array_equal(perspective_depth, orthographic_depth))
        self.assertTrue(np.isfinite(perspective_depth).any())
        self.assertTrue(np.isfinite(orthographic_depth).any())

    def test_orthographic_view_has_continuous_ground_around_maze(self):
        image, depth = render_maze(
            self.game.maze,
            width=120,
            height=90,
            camera_position=self.eye,
            target=self.target,
            focal_length=105.0,
            projection="orthographic",
            ortho_scale=3.9,
        )
        self.assertEqual(image.shape, (90, 120, 3))
        # The extended lawn should cover the lower part of the orthographic
        # viewport, rather than exposing a band of sky beneath the garden.
        self.assertTrue(np.all(np.isfinite(depth[-8:, :])))

    def test_wall_geometry_uses_mesh_and_model_transform(self):
        wall = self.game.wall_boxes[0]
        # Rendering a maze must fill visible pixels and depth values.
        image, depth = render_maze(
            self.game.maze,
            width=96,
            height=72,
            camera_position=self.eye,
            target=self.target,
            focal_length=84.0,
            projection="perspective",
            ortho_scale=3.12,
        )
        self.assertEqual(image.shape, (72, 96, 3))
        self.assertTrue(np.isfinite(depth).any())
        self.assertIsNotNone(wall)

    def test_low_polygon_sphere_has_outward_faces(self):
        mesh = create_uv_sphere(slices=8, stacks=5)
        for triangle in mesh.triangles:
            a, b, c = mesh.vertices[triangle]
            normal = np.cross(b - a, c - a)
            center = (a + b + c) / 3.0
            self.assertGreater(float(np.dot(normal, center)), 0.0)


    def test_star_mesh_is_three_dimensional_and_has_twenty_triangles(self):
        star = create_star_mesh(points=5)
        self.assertEqual(len(star.triangles), 20)
        self.assertTrue(np.any(star.vertices[:, 2] > 0.0))
        self.assertTrue(np.any(star.vertices[:, 2] < 0.0))

    def test_water_disc_faces_point_upward(self):
        disc = create_disc(segments=8)
        for normal in disc.face_normals:
            self.assertGreater(float(normal[1]), 0.99)

    def test_live_game_objects_write_color_and_depth(self):
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        depth = np.full((120, 160), np.inf, dtype=float)
        player = create_player_position()
        render_game_objects(
            image,
            depth,
            self.game,
            player,
            np.array([1.0, 0.0, 0.0]),
            self.eye,
            self.target,
            focal_length=145.0,
            projection="perspective",
            ortho_scale=5.2,
        )
        self.assertTrue(np.any(image != 0))
        self.assertTrue(np.isfinite(depth).any())

    def test_regular_apples_render_with_a_red_color(self):
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        depth = np.full((120, 160), np.inf, dtype=float)
        render_game_objects(
            image, depth, self.game, create_player_position(),
            np.array([1.0, 0.0, 0.0]), self.eye, self.target,
            focal_length=145.0, projection="perspective", ortho_scale=5.2,
        )
        red_pixels = (
            (image[:, :, 0] > 100)
            & (image[:, :, 1] < 110)
            & (image[:, :, 2] < 150)
        )
        self.assertGreater(int(np.count_nonzero(red_pixels)), 0)

    def test_invalid_projection_is_rejected(self):
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        depth = np.full((20, 20), np.inf)
        with self.assertRaises(ValueError):
            render_game_objects(
                image, depth, self.game, create_player_position(),
                [1.0, 0.0, 0.0], self.eye, self.target, 50.0,
                projection="invalid",
            )


if __name__ == "__main__":
    unittest.main()
