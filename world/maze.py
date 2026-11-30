
import random

from config import (
    COLS,
    ROWS,
    START_CELL,
    FINISH_CELL
)


# ==========================================
# MAZE DIRECTIONS
# ==========================================

DIRECTIONS = {
    "N": (0, -1, "S"),
    "E": (1, 0, "W"),
    "S": (0, 1, "N"),
    "W": (-1, 0, "E")
}


# ==========================================
# MAZE GENERATION
# ==========================================

def generate_maze(seed=None):
    """
    Generate a connected maze using
    depth-first search with backtracking.

    The returned structure preserves the
    original game's N/E/S/W wall flags.
    """

    rng = random.Random(seed)

    maze = [
        [
            {
                "walls": {
                    "N": True,
                    "E": True,
                    "S": True,
                    "W": True
                },
                "visited": False
            }
            for _ in range(COLS)
        ]
        for _ in range(ROWS)
    ]

    stack = [START_CELL]

    sx, sy = START_CELL
    maze[sy][sx]["visited"] = True

    while stack:

        x, y = stack[-1]
        neighbors = []

        for direction, (dx, dy, opposite) in DIRECTIONS.items():

            nx = x + dx
            ny = y + dy

            if (
                0 <= nx < COLS
                and 0 <= ny < ROWS
                and not maze[ny][nx]["visited"]
            ):
                neighbors.append(
                    (nx, ny, direction, opposite)
                )

        if neighbors:

            nx, ny, direction, opposite = rng.choice(neighbors)

            # Remove the shared wall
            maze[y][x]["walls"][direction] = False
            maze[ny][nx]["walls"][opposite] = False

            maze[ny][nx]["visited"] = True

            stack.append((nx, ny))

        else:
            stack.pop()

    # Keep the spawn fully enclosed so the player cannot leave the maze
    # before beginning the route.  The finish-side opening remains the exit.
    maze[START_CELL[1]][START_CELL[0]]["walls"]["W"] = True
    maze[FINISH_CELL[1]][FINISH_CELL[0]]["walls"]["E"] = False

    return maze


# ==========================================
# MAZE VALIDATION
# ==========================================

def validate_maze(maze):
    """
    Check maze dimensions, wall consistency,
    the closed spawn, finish exit, and connectivity.
    """

    assert len(maze) == ROWS
    assert all(len(row) == COLS for row in maze)

    # Check that every cell was visited
    for row in maze:
        for cell in row:
            assert cell["visited"] is True

    # Check that neighboring wall flags agree
    for row in range(ROWS):
        for col in range(COLS):

            for direction, (dx, dy, opposite) in DIRECTIONS.items():

                nx = col + dx
                ny = row + dy

                if 0 <= nx < COLS and 0 <= ny < ROWS:

                    current_wall = maze[row][col]["walls"][direction]
                    neighbor_wall = maze[ny][nx]["walls"][opposite]

                    assert current_wall == neighbor_wall, (
                        f"Inconsistent wall at {(col, row)} "
                        f"towards {direction}"
                    )

    # Check entrance and exit
    sx, sy = START_CELL
    fx, fy = FINISH_CELL

    assert maze[sy][sx]["walls"]["W"] is True
    assert maze[fy][fx]["walls"]["E"] is False

    # Check connectivity using breadth-first search
    visited = {START_CELL}
    queue = [START_CELL]

    while queue:

        x, y = queue.pop(0)

        for direction, (dx, dy, opposite) in DIRECTIONS.items():

            nx = x + dx
            ny = y + dy

            if (
                0 <= nx < COLS
                and 0 <= ny < ROWS
                and not maze[y][x]["walls"][direction]
                and (nx, ny) not in visited
            ):
                visited.add((nx, ny))
                queue.append((nx, ny))

    assert len(visited) == COLS * ROWS

    return True
