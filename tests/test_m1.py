
import unittest
import numpy as np

from config import (
    cell_center_3d,
    old_screen_to_world,
    world_to_old_screen,
    PLAYER_START_HEIGHT,
    START_CELL,
    FINISH_CELL,
)

from world.maze import generate_maze, validate_maze


class TestMilestone1(unittest.TestCase):

    def test_cell_center(self):

        result = cell_center_3d(2, 1)

        expected = np.array([2.5, 0.0, 1.5])

        np.testing.assert_allclose(result, expected)

    def test_start_cell(self):

        result = cell_center_3d(*START_CELL)

        expected = np.array([0.5, 0.0, 7.5])

        np.testing.assert_allclose(result, expected)

    def test_original_player_conversion(self):

        result = old_screen_to_world(
            (65, 470),
            PLAYER_START_HEIGHT
        )

        expected = np.array([0.5, 0.22, 7.5])

        np.testing.assert_allclose(result, expected)

    def test_coordinate_round_trip(self):

        original = (65, 470)

        world = old_screen_to_world(original)

        converted_back = world_to_old_screen(world)

        np.testing.assert_allclose(
            converted_back,
            original
        )

    def test_maze_generation(self):

        maze = generate_maze(seed=42)

        self.assertEqual(len(maze), 15)
        self.assertEqual(len(maze[0]), 23)

        self.assertTrue(validate_maze(maze))
        # The western spawn boundary is closed; the finish remains an exit.
        self.assertTrue(maze[START_CELL[1]][START_CELL[0]]["walls"]["W"])
        self.assertFalse(maze[FINISH_CELL[1]][FINISH_CELL[0]]["walls"]["E"])

    def test_maze_reproducibility(self):

        maze_a = generate_maze(seed=42)
        maze_b = generate_maze(seed=42)

        self.assertEqual(maze_a, maze_b)


if __name__ == "__main__":
    unittest.main()
