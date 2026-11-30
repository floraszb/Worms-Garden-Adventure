
import unittest

from world.maze3d import (
    wall_box,
    maze_to_wall_boxes,
    WALL_HEIGHT,
    WALL_THICKNESS
)


def make_closed_2x2_maze():
    """Create a 2x2 maze with every wall initially closed."""

    return [
        [
            {"walls": {"N": True, "E": True, "S": True, "W": True}},
            {"walls": {"N": True, "E": True, "S": True, "W": True}}
        ],
        [
            {"walls": {"N": True, "E": True, "S": True, "W": True}},
            {"walls": {"N": True, "E": True, "S": True, "W": True}}
        ]
    ]


class TestMaze3D(unittest.TestCase):

    def test_north_wall_position(self):
        center, size = wall_box(2, 1, "N")

        self.assertTrue(
            (center == [2.5, 0.375, 1.0]).all()
        )
        self.assertTrue(
            (size == [1.0, 0.75, 0.16]).all()
        )

    def test_south_wall_position(self):
        center, size = wall_box(2, 1, "S")

        self.assertTrue(
            (center == [2.5, 0.375, 2.0]).all()
        )

    def test_west_wall_position(self):
        center, size = wall_box(2, 1, "W")

        self.assertTrue(
            (center == [2.0, 0.375, 1.5]).all()
        )
        self.assertAlmostEqual(size[0], WALL_THICKNESS)

    def test_east_wall_position(self):
        center, size = wall_box(2, 1, "E")

        self.assertTrue(
            (center == [3.0, 0.375, 1.5]).all()
        )

    def test_unknown_direction(self):
        with self.assertRaises(ValueError):
            wall_box(0, 0, "X")

    def test_closed_2x2_wall_count(self):
        maze = make_closed_2x2_maze()
        walls = maze_to_wall_boxes(maze)

        # 4 north + 4 west + 2 east + 2 south
        self.assertEqual(len(walls), 12)

    def test_opening_is_preserved(self):
        maze = make_closed_2x2_maze()

        # Open the western entrance of the top-left cell.
        maze[0][0]["walls"]["W"] = False

        walls = maze_to_wall_boxes(maze)

        west_entrance = [
            wall for wall in walls
            if wall["cell"] == (0, 0)
            and wall["direction"] == "W"
        ]

        self.assertEqual(len(west_entrance), 0)

    def test_wall_dimensions(self):
        maze = make_closed_2x2_maze()
        walls = maze_to_wall_boxes(maze)

        for wall in walls:
            self.assertAlmostEqual(
                wall["size"][1],
                WALL_HEIGHT
            )


if __name__ == "__main__":
    unittest.main()
