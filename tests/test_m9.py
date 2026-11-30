import unittest
import numpy as np

from config import (
    PLAYER_RADIUS_3D,
    PLAYER_START_HEIGHT,
    JUMP_GRAVITY_3D,
    JUMP_SPEED_3D,
    JUMP_COOLDOWN,
    WATER_HOLE_RADIUS_3D,
    ENEMY_RADIUS_3D
)

from physics.jumping import JumpController
from physics.hazards import water_collision, bird_collision


class TestJumping(unittest.TestCase):

    def setUp(self):
        self.jump = JumpController(
            ground_height=PLAYER_START_HEIGHT,
            gravity=JUMP_GRAVITY_3D,
            jump_speed=JUMP_SPEED_3D,
            cooldown=JUMP_COOLDOWN
        )

    def test_player_starts_grounded(self):
        self.assertTrue(self.jump.is_grounded)
        self.assertAlmostEqual(
            self.jump.height,
            PLAYER_START_HEIGHT
        )

    def test_jump_starts_successfully(self):
        self.assertTrue(self.jump.start_jump())
        self.assertTrue(self.jump.is_airborne)

    def test_second_jump_is_not_allowed_midair(self):
        self.assertTrue(self.jump.start_jump())
        self.assertFalse(self.jump.start_jump())

    def test_jump_height_increases(self):
        self.jump.start_jump()

        initial_height = self.jump.height
        new_height = self.jump.update(0.1)

        self.assertGreater(new_height, initial_height)

    def test_jump_reaches_expected_approximate_peak(self):
        self.jump.start_jump()

        maximum_height = self.jump.height

        for _ in range(100):
            maximum_height = max(
                maximum_height,
                self.jump.update(0.01)
            )

        expected_peak = (
            PLAYER_START_HEIGHT
            + JUMP_SPEED_3D ** 2 / (2 * JUMP_GRAVITY_3D)
        )

        self.assertAlmostEqual(
            maximum_height,
            expected_peak,
            delta=0.02
        )

    def test_player_returns_to_ground(self):
        self.jump.start_jump()

        for _ in range(100):
            self.jump.update(0.01)

        self.assertTrue(self.jump.is_grounded)
        self.assertAlmostEqual(
            self.jump.height,
            PLAYER_START_HEIGHT
        )

    def test_reset_restores_grounded_state(self):
        self.jump.start_jump()
        self.jump.update(0.1)
        self.jump.reset()

        self.assertTrue(self.jump.is_grounded)
        self.assertEqual(self.jump.vertical_speed, 0.0)
        self.assertEqual(self.jump.cooldown_remaining, 0.0)


class TestWaterCollision(unittest.TestCase):

    def setUp(self):
        self.water_position = np.array([2.0, 0.0, 2.0])

    def test_grounded_player_collides_with_water(self):
        player = np.array([2.0, PLAYER_RADIUS_3D, 2.0])

        self.assertTrue(
            water_collision(
                player,
                PLAYER_RADIUS_3D,
                self.water_position,
                WATER_HOLE_RADIUS_3D
            )
        )

    def test_jumping_player_can_avoid_water(self):
        player = np.array([2.0, 0.8, 2.0])

        self.assertFalse(
            water_collision(
                player,
                PLAYER_RADIUS_3D,
                self.water_position,
                WATER_HOLE_RADIUS_3D
            )
        )

    def test_player_far_from_water_does_not_collide(self):
        player = np.array([5.0, PLAYER_RADIUS_3D, 5.0])

        self.assertFalse(
            water_collision(
                player,
                PLAYER_RADIUS_3D,
                self.water_position,
                WATER_HOLE_RADIUS_3D
            )
        )


class TestBirdCollision(unittest.TestCase):

    def setUp(self):
        self.player = np.array([2.0, 0.22, 2.0])
        self.bird = np.array([2.0, 0.55, 2.0])

    def test_nearby_bird_collides(self):
        self.assertTrue(
            bird_collision(
                self.player,
                PLAYER_RADIUS_3D,
                self.bird,
                ENEMY_RADIUS_3D
            )
        )

    def test_distant_bird_does_not_collide(self):
        bird = np.array([5.0, 0.55, 5.0])

        self.assertFalse(
            bird_collision(
                self.player,
                PLAYER_RADIUS_3D,
                bird,
                ENEMY_RADIUS_3D
            )
        )

    def test_vertical_separation_prevents_collision(self):
        bird = np.array([2.0, 3.0, 2.0])

        self.assertFalse(
            bird_collision(
                self.player,
                PLAYER_RADIUS_3D,
                bird,
                ENEMY_RADIUS_3D
            )
        )


if __name__ == "__main__":
    unittest.main()