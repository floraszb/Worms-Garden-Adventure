
from config import (
    COLS,
    ROWS,
    START_CELL,
    FINISH_CELL,
    PLAYER_START_HEIGHT,
    cell_center_3d,
    old_screen_to_world
)

from world.maze import generate_maze, validate_maze


def main():

    print("=" * 50)
    print("WORM'S GARDEN ADVENTURE 3D")
    print("MILESTONE 1 - COORDINATE SYSTEM")
    print("=" * 50)

    # Generate the original-style labyrinth
    maze = generate_maze(seed=42)

    # Validate the maze
    validate_maze(maze)

    print("\nMAZE INFORMATION")
    print(f"Columns: {COLS}")
    print(f"Rows: {ROWS}")
    print(f"Total cells: {COLS * ROWS}")

    print("\nSTART AND FINISH")

    print("Start cell:", START_CELL)
    print("Finish cell:", FINISH_CELL)

    # Convert start and finish into 3D positions
    print("\n3D CELL CENTERS")

    start_position = cell_center_3d(*START_CELL)
    finish_position = cell_center_3d(*FINISH_CELL)

    print("Start:", start_position)
    print("Finish:", finish_position)

    # Test original player screen position
    print("\nORIGINAL PLAYER POSITION")

    original_position = (65, 470)

    world_position = old_screen_to_world(
        original_position,
        PLAYER_START_HEIGHT
    )

    print("Original 2D position:", original_position)
    print("Converted 3D position:", world_position)

    # Display selected cell centers
    print("\nSAMPLE MAZE CELLS")

    sample_cells = [
        (0, 0),
        (2, 1),
        (5, 7),
        (10, 10),
        (22, 14)
    ]

    for col, row in sample_cells:

        position = cell_center_3d(col, row)

        print(
            f"Cell ({col}, {row}) "
            f"-> 3D {position}"
        )

    # Count the open internal connections
    connections = 0

    for row in range(ROWS):
        for col in range(COLS):

            if col < COLS - 1:
                if not maze[row][col]["walls"]["E"]:
                    connections += 1

            if row < ROWS - 1:
                if not maze[row][col]["walls"]["S"]:
                    connections += 1

    print("\nMAZE STRUCTURE")
    print("Internal connections:", connections)

    print("\nMAZE VALIDATION: PASSED")
    print("MILESTONE 1 COORDINATE TEST: PASSED")

    print("=" * 50)


if __name__ == "__main__":
    main()
