import math
import random

import numpy as np

from dataclasses import dataclass

from config import (
    COLS,
    ROWS,
    START_CELL,
    FINISH_CELL,
    CELL,
    PLAYER_RADIUS_3D,
    PLAYER_START_HEIGHT,
    WATER_HOLE_COUNT,
    WATER_HOLE_RADIUS_3D,
    WATER_SAFE_CLEARANCE_3D,
    ENEMY_RADIUS_3D,
    ENEMY_SPEED_3D,
    cell_center_3d
)

from world.maze import generate_maze, DIRECTIONS
from world.maze3d import maze_to_wall_boxes

from physics.hazards import (
    water_collision,
    bird_collision
)


# ==========================================
# GAME CONSTANTS
# ==========================================

TOTAL_APPLES = 4

SILVER_VALUE = 50
GOLD_VALUE = 100

APPLE_RADIUS_3D = 12 / CELL
APPLE_HEIGHT = 0.28
APPLE_BOB_AMPLITUDE = 0.05
APPLE_BOB_FREQUENCY = 1.5

BIRD_HEIGHT = 0.55
BIRD_WING_FREQUENCY = 9.0

FINISH_RADIUS_3D = 17 / CELL

MAX_BIRDS = 8


# ==========================================
# MAZE NAVIGATION
# ==========================================

def get_available_neighbors(maze, cell):
    """
    Return neighboring cells connected by open passages.

    A bird can only move through a connection whose
    corresponding wall flag is False.
    """

    x, y = cell

    neighbors = []

    for direction, (dx, dy, opposite) in DIRECTIONS.items():

        if not maze[y][x]["walls"][direction]:

            nx = x + dx
            ny = y + dy

            if 0 <= nx < COLS and 0 <= ny < ROWS:
                neighbors.append((nx, ny))

    return neighbors


# ==========================================
# WATER HAZARD
# ==========================================

@dataclass
class WaterHole:
    cell: tuple
    phase: float

    @property
    def position(self):
        """
        World-space center of the water hazard.
        """

        return cell_center_3d(
            *self.cell,
            height=0.0
        )


# ==========================================
# APPLE
# ==========================================

@dataclass
class Apple:
    cell: tuple
    kind: str
    value: int
    phase: float = 0.0
    collected: bool = False

    @property
    def radius(self):
        return APPLE_RADIUS_3D

    def position_at(self, elapsed_time):
        """
        Return the animated 3D apple position.

        The exact same position must be used for
        rendering and collision detection.
        """

        position = cell_center_3d(
            *self.cell,
            height=APPLE_HEIGHT
        )

        bob = APPLE_BOB_AMPLITUDE * math.sin(
            2.0 * math.pi
            * APPLE_BOB_FREQUENCY
            * elapsed_time
            + self.phase
        )

        position[1] += bob

        return position


# ==========================================
# BIRD ENEMY
# ==========================================

@dataclass
class Bird:
    cell: tuple
    target: tuple
    previous: tuple

    speed: float
    phase: float = 0.0

    def __post_init__(self):
        self.position = cell_center_3d(
            *self.cell,
            height=BIRD_HEIGHT
        )

    @property
    def target_position(self):
        return cell_center_3d(
            *self.target,
            height=BIRD_HEIGHT
        )

    def wing_angle(self, elapsed_time):
        """
        Return the animated wing angle in radians.
        """

        return (
            0.45
            * math.sin(
                BIRD_WING_FREQUENCY * elapsed_time
                + self.phase
            )
        )

    def heading(self):
        """
        Return the horizontal direction toward the target.

        This can be used to rotate the bird model so
        it faces the direction in which it is flying.
        """

        direction = self.target_position - self.position
        direction[1] = 0.0

        length = np.linalg.norm(direction)

        if length < 1e-10:
            return 0.0

        return math.atan2(direction[0], direction[2])

    def update(self, dt, maze, rng):
        """
        Move the bird toward its next connected cell.

        The previous cell is avoided whenever another
        open neighboring cell is available.
        """

        target_position = self.target_position

        direction = target_position - self.position
        distance = np.linalg.norm(direction)

        # The source game changes targets when the
        # enemy comes within 2 pixels of its target.
        arrival_tolerance = 2 / CELL

        if distance <= arrival_tolerance:

            self.position = target_position.copy()

            self.previous = self.cell
            self.cell = self.target

            neighbors = get_available_neighbors(
                maze,
                self.cell
            )

            if neighbors:

                alternatives = [
                    neighbor
                    for neighbor in neighbors
                    if neighbor != self.previous
                ]

                choices = alternatives if alternatives else neighbors

                self.target = rng.choice(choices)

            return

        if distance < 1e-10:
            return

        direction /= distance

        movement = self.speed * dt

        if movement >= distance:
            self.position = target_position.copy()
        else:
            self.position += direction * movement


# ==========================================
# GAME SESSION
# ==========================================

class GameSession:
    """
    Owns the current level and persistent game progress.

    The maze, hazards, apples, birds and collision
    wall boxes are regenerated together on every level.
    """

    def __init__(self, seed=None):

        self.rng = random.Random(seed)

        self.level = 1
        self.score = 0
        self.elapsed_time = 0.0
        self.level_completed = False
        self.completed_level_number = None

        self.generate_level()

    # ======================================
    # LEVEL GENERATION
    # ======================================

    def generate_level(self):
        """
        Generate a fresh maze and all level objects.

        Score and current level are not changed here.
        """

        self.elapsed_time = 0.0
        self.level_completed = False
        self.completed_level_number = None

        # Use a reproducible seed from this session's RNG.
        maze_seed = self.rng.randrange(0, 2**32)

        self.maze = generate_maze(seed=maze_seed)

        # Rebuild collision geometry once per level.
        self.wall_boxes = maze_to_wall_boxes(self.maze)

        self.collected_apples = 0

        self.water_holes = []
        self.apples = []
        self.birds = []

        self.generate_water_holes()
        self.generate_apples()
        self.generate_birds()

    # ======================================
    # WATER PLACEMENT
    # ======================================

    def generate_water_holes(self):
        """
        Place exactly WATER_HOLE_COUNT hazards.

        Start and finish cells are excluded.
        """

        available_cells = [
            (col, row)
            for row in range(ROWS)
            for col in range(COLS)
            if (col, row) not in (
                START_CELL,
                FINISH_CELL
            )
        ]

        if len(available_cells) < WATER_HOLE_COUNT:
            raise ValueError("Not enough cells for water hazards.")

        self.rng.shuffle(available_cells)

        selected_cells = available_cells[:WATER_HOLE_COUNT]

        self.water_holes = [
            WaterHole(
                cell=cell,
                phase=self.rng.uniform(0.0, 2.0 * math.pi)
            )
            for cell in selected_cells
        ]

        self.water_cells = set(selected_cells)

    # ======================================
    # APPLE PLACEMENT
    # ======================================

    def generate_apples(self):
        """
        Place exactly four apples.

        Three silver apples are worth 50 points.
        One gold apple is worth 100 points.

        Apples cannot overlap water cells, the start,
        or the finish.
        """

        available_cells = [
            (col, row)
            for row in range(ROWS)
            for col in range(COLS)
            if (
                (col, row) not in (START_CELL, FINISH_CELL)
                and (col, row) not in self.water_cells
            )
        ]

        self.rng.shuffle(available_cells)

        rewards = [
            ("silver", SILVER_VALUE),
            ("silver", SILVER_VALUE),
            ("silver", SILVER_VALUE),
            ("gold", GOLD_VALUE)
        ]

        self.apples = []

        for cell, (kind, value) in zip(
            available_cells,
            rewards
        ):

            self.apples.append(
                Apple(
                    cell=cell,
                    kind=kind,
                    value=value,
                    phase=cell[0] * CELL
                )
            )

    # ======================================
    # BIRD PLACEMENT
    # ======================================

    def generate_birds(self):
        """
        Place birds on valid maze cells.

        Bird count increases with level, up to 8.
        Birds cannot start on water, start, or finish.
        """

        bird_count = min(
            2 + self.level,
            MAX_BIRDS
        )

        available_cells = [
            (col, row)
            for row in range(ROWS)
            for col in range(COLS)
            if (
                (col, row) not in (START_CELL, FINISH_CELL)
                and (col, row) not in self.water_cells
            )
        ]

        self.rng.shuffle(available_cells)

        self.birds = []

        for cell in available_cells:

            if len(self.birds) >= bird_count:
                break

            neighbors = get_available_neighbors(
                self.maze,
                cell
            )

            if not neighbors:
                continue

            bird = Bird(
                cell=cell,
                target=self.rng.choice(neighbors),
                previous=cell,
                speed=(
                    ENEMY_SPEED_3D
                    + self.rng.uniform(-10.0, 20.0) / CELL
                ),
                phase=self.rng.uniform(
                    0.0,
                    2.0 * math.pi
                )
            )

            self.birds.append(bird)

    # ======================================
    # UPDATE
    # ======================================

    def update(self, dt):
        """
        Update the level timer and bird movement.
        """

        if dt < 0:
            raise ValueError("Delta time cannot be negative.")

        if self.level_completed:
            return

        self.elapsed_time += dt

        for bird in self.birds:
            bird.update(
                dt,
                self.maze,
                self.rng
            )

    # ======================================
    # HAZARD COLLISIONS
    # ======================================

    def check_hazard_collisions(
        self,
        player_position,
        player_radius=PLAYER_RADIUS_3D
    ):
        """
        Check water hazards first, then birds.

        Returns:
            "water" if the player hits water
            "bird" if the player hits a bird
            None if no collision occurs
        """

        for hole in self.water_holes:

            if water_collision(
                player_position,
                player_radius,
                hole.position,
                WATER_HOLE_RADIUS_3D,
                WATER_SAFE_CLEARANCE_3D
            ):
                return "water"

        for bird in self.birds:

            if bird_collision(
                player_position,
                player_radius,
                bird.position,
                ENEMY_RADIUS_3D
            ):
                return "bird"

        return None

    # ======================================
    # APPLE COLLECTION
    # ======================================

    def collect_apples(
        self,
        player_position,
        player_radius=PLAYER_RADIUS_3D
    ):
        """
        Collect apples within the combined 3D radius.

        Returns a list of newly collected apples.
        """

        player_position = np.asarray(
            player_position,
            dtype=float
        )

        newly_collected = []

        for apple in self.apples:

            if apple.collected:
                continue

            apple_position = apple.position_at(
                self.elapsed_time
            )

            distance = np.linalg.norm(
                player_position - apple_position
            )

            collection_distance = (
                player_radius + apple.radius
            )

            if distance < collection_distance:

                apple.collected = True

                self.score += apple.value
                self.collected_apples += 1

                newly_collected.append(apple)

        return newly_collected

    # ======================================
    # RANDOM TELEPORT
    # ======================================

    def random_safe_teleport_position(self, current_position):
        """Choose a distant, unoccupied cell center for the teleport key.

        The destination is always inside the maze, outside water hazards,
        away from live apples and current bird positions, and at least three
        cells from the worm where a safe option is available.
        """
        current_position = np.asarray(current_position, dtype=float)
        current_cell = (int(current_position[0]), int(current_position[2]))
        blocked_cells = set(self.water_cells)
        blocked_cells.update(
            apple.cell for apple in self.apples if not apple.collected
        )
        blocked_cells.update((START_CELL, FINISH_CELL, current_cell))

        bird_positions = [
            np.asarray(bird.position, dtype=float)
            for bird in self.birds
        ]
        bird_clearance = PLAYER_RADIUS_3D + ENEMY_RADIUS_3D + 0.20

        candidates = []
        distant_candidates = []
        for row in range(ROWS):
            for col in range(COLS):
                cell = (col, row)
                if cell in blocked_cells:
                    continue

                destination = cell_center_3d(
                    col, row, height=PLAYER_START_HEIGHT
                )
                distance_from_player = float(
                    np.linalg.norm(destination[[0, 2]] - current_position[[0, 2]])
                )
                if distance_from_player < 1.0:
                    continue

                if any(
                    np.linalg.norm(destination[[0, 2]] - bird[[0, 2]])
                    < bird_clearance
                    for bird in bird_positions
                ):
                    continue

                candidates.append(destination)
                if distance_from_player >= 3.0:
                    distant_candidates.append(destination)

        safe_options = distant_candidates or candidates
        if not safe_options:
            raise RuntimeError("No safe teleport destination is available.")

        return self.rng.choice(safe_options).copy()

    # ======================================
    # FINISH AND LEVEL PROGRESSION
    # ======================================

    def check_finish(self, player_position):
        """
        Check whether the player has reached the exit.

        The exit only advances the level if all four
        apples have been collected.

        Returns:
            "completed" when the level-complete state is entered
            "incomplete" if the player reached the exit early
            None if the player is not at the exit
        """

        finish_position = cell_center_3d(
            *FINISH_CELL,
            height=PLAYER_START_HEIGHT
        )

        distance = np.linalg.norm(
            np.asarray(player_position, dtype=float)
            - finish_position
        )

        if distance >= FINISH_RADIUS_3D:
            return None

        if self.collected_apples != TOTAL_APPLES:
            return "incomplete"

        # Keep the completed maze in place until the player chooses to
        # continue. This gives the preview a stable scene for its level-end UI.
        self.level_completed = True
        self.completed_level_number = self.level
        return "completed"

    def advance_to_next_level(self):
        """Generate the next level after the completion screen is accepted."""
        if not self.level_completed:
            return False

        self.level += 1
        self.generate_level()
        return True

    def complete_level(self):
        """Compatibility wrapper for advancing after a completed level."""
        return self.advance_to_next_level()

    # ======================================
    # FULL RESTART
    # ======================================

    def restart(self):
        """
        Restart the entire run.

        Matches the original R-key behavior:
        score resets, level returns to 1.
        """

        self.score = 0
        self.level = 1

        self.generate_level()

    # ======================================
    # CONVENIENCE PROPERTIES
    # ======================================

    @property
    def all_apples_collected(self):
        return self.collected_apples == TOTAL_APPLES

    @property
    def remaining_apples(self):
        return TOTAL_APPLES - self.collected_apples