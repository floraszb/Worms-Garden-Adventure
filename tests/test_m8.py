import unittest
import numpy as np

from config import (
    PLAYER_RADIUS_3D,
    PLAYER_SPEED_3D,
    PLAYER_START_HEIGHT,
    START_CELL,
    WORLD_WALL_THICKNESS,
    cell_center_3d
)

from physics.movement import (
    create_player_position,
    movement_direction,
    circle_hits_wall,
    move_player
)

from world.maze import generate_maze
from world.maze3d import maze_to_wall_boxes


# ==========================================
# TEST INPUT HELPERS
# ==========================================

class FakePygame:
    K_w = "w"
    K_a = "a"
    K_s = "s"
    K_d = "d"
    K_UP = "up"
    K_LEFT = "left"
    K_DOWN = "down"
    K_RIGHT = "right"


class FakeKeys:
    def __init__(self, pressed=None):
        self.pressed = pressed or {}

    def __getitem__(self, key):
        return self.pressed.get(key, False)


# ==========================================
# TEST WALL
# ==========================================

def make_test_wall():
    """
    Create a wall centered at X=1, Z=0.5.

    Its X/Z footprint is:
        X: 0.92 to 1.08
        Z: 0.00 to 1.00
    """

    return [{
        "center": np.array([1.0, 0.375, 0.5]),
        "size": np.array([
            WORLD_WALL_THICKNESS,
            0.75,
            1.0
        ])
    }]


# ==========================================
# MOVEMENT TESTS
# ==========================================

class TestPlayerMovement(unittest.TestCase):

    def test_player_starts_at_original_start_cell(self):

        position = create_player_position()

        expected = cell_center_3d(
            *START_CELL,
            height=PLAYER_START_HEIGHT
        )

        np.testing.assert_allclose(position, expected)

    def test_player_radius_and_speed_match_original_game(self):

        self.assertAlmostEqual(PLAYER_RADIUS_3D, 0.22)
        self.assertAlmostEqual(PLAYER_SPEED_3D, 4.6)

    def test_no_input_produces_zero_direction(self):

        direction = movement_direction(
            FakeKeys(),
            FakePygame
        )

        np.testing.assert_array_equal(
            direction,
            np.array([0.0, 0.0, 0.0])
        )

    def test_w_moves_toward_top_of_default_camera_view(self):

        direction = movement_direction(
            FakeKeys({"w": True}),
            FakePygame
        )

        np.testing.assert_array_equal(
            direction,
            np.array([0.0, 0.0, 1.0])
        )

    def test_s_moves_toward_bottom_of_default_camera_view(self):

        direction = movement_direction(
            FakeKeys({"s": True}),
            FakePygame
        )

        np.testing.assert_array_equal(
            direction,
            np.array([0.0, 0.0, -1.0])
        )

    def test_a_moves_west(self):

        direction = movement_direction(
            FakeKeys({"a": True}),
            FakePygame
        )

        np.testing.assert_array_equal(
            direction,
            np.array([-1.0, 0.0, 0.0])
        )

    def test_d_moves_east(self):

        direction = movement_direction(
            FakeKeys({"d": True}),
            FakePygame
        )

        np.testing.assert_array_equal(
            direction,
            np.array([1.0, 0.0, 0.0])
        )


    def test_arrow_keys_follow_default_camera_view(self):
        expected = {
            "up": np.array([0.0, 0.0, 1.0]),
            "down": np.array([0.0, 0.0, -1.0]),
            "left": np.array([-1.0, 0.0, 0.0]),
            "right": np.array([1.0, 0.0, 0.0]),
        }
        for key, direction_expected in expected.items():
            with self.subTest(key=key):
                direction = movement_direction(FakeKeys({key: True}), FakePygame)
                np.testing.assert_array_equal(direction, direction_expected)

    def test_wasd_and_arrow_keys_can_be_combined(self):
        direction = movement_direction(
            FakeKeys({"w": True, "right": True}),
            FakePygame,
        )
        self.assertAlmostEqual(np.linalg.norm(direction), 1.0)
        self.assertGreater(direction[0], 0.0)
        self.assertGreater(direction[2], 0.0)

    def test_diagonal_direction_is_normalized(self):

        direction = movement_direction(
            FakeKeys({
                "w": True,
                "d": True
            }),
            FakePygame
        )

        self.assertAlmostEqual(
            np.linalg.norm(direction),
            1.0
        )

        self.assertGreater(direction[0], 0)
        self.assertGreater(direction[2], 0)

    def test_camera_forward_rotates_with_camera_yaw(self):
        # At a quarter turn, the camera looks toward -X instead of +Z.
        direction = movement_direction(
            FakeKeys({"up": True}),
            FakePygame,
            camera_yaw=np.pi / 2,
        )
        np.testing.assert_allclose(direction, [-1.0, 0.0, 0.0], atol=1e-12)

    def test_camera_right_rotates_with_camera_yaw(self):
        # At a quarter turn, screen-right points along +Z.
        direction = movement_direction(
            FakeKeys({"right": True}),
            FakePygame,
            camera_yaw=np.pi / 2,
        )
        np.testing.assert_allclose(direction, [0.0, 0.0, 1.0], atol=1e-12)

    def test_camera_relative_diagonal_is_normalized_at_any_yaw(self):
        direction = movement_direction(
            FakeKeys({"w": True, "d": True}),
            FakePygame,
            camera_yaw=0.73,
        )
        self.assertAlmostEqual(np.linalg.norm(direction), 1.0)

    def test_opposite_inputs_cancel_at_rotated_camera_angle(self):
        direction = movement_direction(
            FakeKeys({"up": True, "down": True, "left": True, "right": True}),
            FakePygame,
            camera_yaw=1.2,
        )
        np.testing.assert_allclose(direction, [0.0, 0.0, 0.0], atol=1e-12)

    def test_movement_is_frame_rate_independent(self):

        start = np.array([2.0, 0.22, 2.0])

        direction = np.array([1.0, 0.0, 0.0])

        result = move_player(
            start,
            direction,
            dt=0.5,
            wall_boxes=[],
        )

        expected_x = 2.0 + PLAYER_SPEED_3D * 0.5

        self.assertAlmostEqual(
            result[0],
            expected_x
        )

        self.assertAlmostEqual(result[2], 2.0)

    def test_diagonal_movement_does_not_increase_speed(self):

        start = np.array([2.0, 0.22, 2.0])

        direction = np.array([1.0, 0.0, 1.0])

        result = move_player(
            start,
            direction,
            dt=0.5,
            wall_boxes=[]
        )

        distance = np.linalg.norm(
            result[[0, 2]] - start[[0, 2]]
        )

        expected_distance = PLAYER_SPEED_3D * 0.5

        self.assertAlmostEqual(
            distance,
            expected_distance,
            places=6
        )

    def test_vertical_height_is_not_changed_by_horizontal_movement(self):

        start = np.array([2.0, 0.35, 2.0])

        result = move_player(
            start,
            np.array([1.0, 0.0, 0.0]),
            dt=0.5,
            wall_boxes=[]
        )

        self.assertAlmostEqual(result[1], 0.35)

    def test_original_position_is_not_modified(self):

        start = np.array([2.0, 0.22, 2.0])
        original = start.copy()

        move_player(
            start,
            np.array([1.0, 0.0, 0.0]),
            dt=0.5,
            wall_boxes=[]
        )

        np.testing.assert_array_equal(start, original)


# ==========================================
# COLLISION TESTS
# ==========================================

class TestWallCollision(unittest.TestCase):

    def setUp(self):
        self.wall_boxes = make_test_wall()

    def test_player_detects_wall_overlap(self):

        position = np.array([0.8, 0.22, 0.5])

        self.assertTrue(
            circle_hits_wall(
                position,
                PLAYER_RADIUS_3D,
                self.wall_boxes
            )
        )

    def test_player_does_not_collide_when_far_from_wall(self):

        position = np.array([0.5, 0.22, 1.5])

        self.assertFalse(
            circle_hits_wall(
                position,
                PLAYER_RADIUS_3D,
                self.wall_boxes
            )
        )

    def test_player_can_touch_wall_without_being_penetrating(self):

        position = np.array([0.7, 0.22, 0.5])

        self.assertFalse(
            circle_hits_wall(
                position,
                PLAYER_RADIUS_3D,
                self.wall_boxes
            )
        )

    def test_player_cannot_pass_through_wall(self):

        start = np.array([0.5, 0.22, 0.5])

        result = move_player(
            start,
            np.array([1.0, 0.0, 0.0]),
            dt=1.0,
            wall_boxes=self.wall_boxes
        )

        # The wall begins at X=0.92.
        # The player must remain outside it.
        self.assertLessEqual(
            result[0],
            0.92 - PLAYER_RADIUS_3D + WORLD_WALL_THICKNESS / 2
        )

        self.assertGreater(result[0], start[0])

    def test_player_can_slide_along_wall(self):

        start = np.array([0.7, 0.22, 0.5])

        direction = np.array([1.0, 0.0, 0.4])

        result = move_player(
            start,
            direction,
            dt=0.2,
            wall_boxes=self.wall_boxes
        )

        # X movement is blocked by the wall.
        self.assertAlmostEqual(result[0], start[0])

        # Z movement remains possible.
        self.assertGreater(result[2], start[2])

    def test_spawn_boundary_is_closed_and_blocks_escape(self):

        maze = generate_maze(seed=42)
        wall_boxes = maze_to_wall_boxes(maze)

        start = create_player_position()
        result = move_player(
            start,
            np.array([-1.0, 0.0, 0.0]),
            dt=0.5,
            wall_boxes=wall_boxes,
        )

        # The western boundary wall is present and collision keeps the
        # player's full circular footprint inside the starting cell.
        self.assertTrue(maze[START_CELL[1]][START_CELL[0]]["walls"]["W"])
        self.assertLess(result[0], start[0])
        self.assertGreaterEqual(result[0], WORLD_WALL_THICKNESS / 2 + PLAYER_RADIUS_3D)


# ==========================================
# INVALID INPUT TESTS
# ==========================================

class TestMovementValidation(unittest.TestCase):

    def test_negative_delta_time_is_rejected(self):

        with self.assertRaises(ValueError):

            move_player(
                np.array([1.0, 0.22, 1.0]),
                np.array([1.0, 0.0, 0.0]),
                dt=-0.1,
                wall_boxes=[]
            )

    def test_invalid_position_shape_is_rejected(self):

        with self.assertRaises(ValueError):

            move_player(
                np.array([1.0, 2.0]),
                np.array([1.0, 0.0, 0.0]),
                dt=0.1,
                wall_boxes=[]
            )


if __name__ == "__main__":
    unittest.main()