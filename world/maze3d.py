
import numpy as np


WALL_HEIGHT = 0.75
WALL_THICKNESS = 8 / 50  # 0.16 world units


def wall_box(col, row, direction):
    """
    Calculate the 3D center position and size of one maze wall.

    World axes:
        X = east
        Y = up
        Z = south
    """

    if direction == "N":
        center = (col + 0.5, WALL_HEIGHT / 2, row)
        size = (1.0, WALL_HEIGHT, WALL_THICKNESS)

    elif direction == "S":
        center = (col + 0.5, WALL_HEIGHT / 2, row + 1)
        size = (1.0, WALL_HEIGHT, WALL_THICKNESS)

    elif direction == "W":
        center = (col, WALL_HEIGHT / 2, row + 0.5)
        size = (WALL_THICKNESS, WALL_HEIGHT, 1.0)

    elif direction == "E":
        center = (col + 1, WALL_HEIGHT / 2, row + 0.5)
        size = (WALL_THICKNESS, WALL_HEIGHT, 1.0)

    else:
        raise ValueError(f"Unknown wall direction: {direction}")

    return np.array(center, dtype=float), np.array(size, dtype=float)


def maze_to_wall_boxes(maze):
    """
    Convert the original 2D maze wall flags into 3D wall boxes.

    Each physical wall is generated only once.
    """

    rows = len(maze)
    cols = len(maze[0])

    wall_boxes = []

    for row in range(rows):
        for col in range(cols):

            walls = maze[row][col]["walls"]

            # Generate north walls for every cell.
            if walls["N"]:
                center, size = wall_box(col, row, "N")

                wall_boxes.append({
                    "center": center,
                    "size": size,
                    "cell": (col, row),
                    "direction": "N"
                })

            # Generate west walls for every cell.
            if walls["W"]:
                center, size = wall_box(col, row, "W")

                wall_boxes.append({
                    "center": center,
                    "size": size,
                    "cell": (col, row),
                    "direction": "W"
                })

            # Only the rightmost cells generate east boundary walls.
            if col == cols - 1 and walls["E"]:
                center, size = wall_box(col, row, "E")

                wall_boxes.append({
                    "center": center,
                    "size": size,
                    "cell": (col, row),
                    "direction": "E"
                })

            # Only the bottom cells generate south boundary walls.
            if row == rows - 1 and walls["S"]:
                center, size = wall_box(col, row, "S")

                wall_boxes.append({
                    "center": center,
                    "size": size,
                    "cell": (col, row),
                    "direction": "S"
                })

    return wall_boxes


def maze_dimensions(maze):
    """Return the maze dimensions as (columns, rows)."""

    return len(maze[0]), len(maze)
