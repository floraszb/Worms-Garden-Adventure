import unittest
import numpy as np

from config import (
    START_CELL,
    FINISH_CELL,
    WATER_HOLE_COUNT
)

from game.state import (
    GameSession,
    TOTAL_APPLES,
    SILVER_VALUE,
    GOLD_VALUE,
    get_available_neighbors
)

from config import cell_center_3d, PLAYER_START_HEIGHT


class TestLevelGeneration(unittest.TestCase):

    def setUp(self):
        self.game = GameSession(seed=42)

    def test_maze_has_original_dimensions(self):
        self.assertEqual(len(self.game.maze), 15)
        self.assertEqual(len(self.game.maze[0]), 23)

    def test_exactly_nine_water_hazards(self):
        self.assertEqual(
            len(self.game.water_holes),
            WATER_HOLE_COUNT
        )

    def test_water_excludes_start_and_finish(self):
        for hole in self.game.water_holes:
            self.assertNotIn(
                hole.cell,
                (START_CELL, FINISH_CELL)
            )

    def test_exactly_four_apples(self):
        self.assertEqual(
            len(self.game.apples),
            TOTAL_APPLES
        )

    def test_three_silver_and_one_gold_apple(self):
        silver = [
            apple for apple in self.game.apples
            if apple.kind == "silver"
        ]

        gold = [
            apple for apple in self.game.apples
            if apple.kind == "gold"
        ]

        self.assertEqual(len(silver), 3)
        self.assertEqual(len(gold), 1)

        self.assertTrue(
            all(apple.value == SILVER_VALUE for apple in silver)
        )

        self.assertEqual(gold[0].value, GOLD_VALUE)

    def test_apple_cells_are_unique(self):
        cells = [apple.cell for apple in self.game.apples]
        self.assertEqual(len(cells), len(set(cells)))

    def test_apples_do_not_overlap_water(self):
        for apple in self.game.apples:
            self.assertNotIn(apple.cell, self.game.water_cells)

    def test_apples_exclude_start_and_finish(self):
        for apple in self.game.apples:
            self.assertNotIn(
                apple.cell,
                (START_CELL, FINISH_CELL)
            )

    def test_initial_bird_count_is_three(self):
        # Original rule: min(2 + level, 8).
        # At level 1, this gives 3 birds.
        self.assertEqual(len(self.game.birds), 3)

    def test_birds_exclude_water_start_and_finish(self):
        for bird in self.game.birds:
            self.assertNotIn(
                bird.cell,
                self.game.water_cells
            )

            self.assertNotIn(
                bird.cell,
                (START_CELL, FINISH_CELL)
            )

    def test_bird_targets_an_open_neighbor(self):
        for bird in self.game.birds:
            neighbors = get_available_neighbors(
                self.game.maze,
                bird.cell
            )

            self.assertIn(bird.target, neighbors)

    def test_reproducible_generation(self):
        another = GameSession(seed=42)

        self.assertEqual(
            self.game.water_cells,
            another.water_cells
        )

        self.assertEqual(
            [apple.cell for apple in self.game.apples],
            [apple.cell for apple in another.apples]
        )

        self.assertEqual(
            [bird.cell for bird in self.game.birds],
            [bird.cell for bird in another.birds]
        )

    def test_random_teleport_destination_is_inside_a_safe_cell(self):
        from config import PLAYER_RADIUS_3D
        from game.state import ENEMY_RADIUS_3D
        from physics.movement import circle_hits_wall

        current = cell_center_3d(2, 2, height=PLAYER_START_HEIGHT)
        destination = self.game.random_safe_teleport_position(current)
        cell = (int(destination[0]), int(destination[2]))

        self.assertNotIn(cell, (START_CELL, FINISH_CELL))
        self.assertNotIn(cell, self.game.water_cells)
        self.assertFalse(circle_hits_wall(
            destination, PLAYER_RADIUS_3D, self.game.wall_boxes
        ))
        self.assertGreaterEqual(
            np.linalg.norm(destination[[0, 2]] - current[[0, 2]]), 1.0
        )
        for apple in self.game.apples:
            if not apple.collected:
                self.assertNotEqual(cell, apple.cell)
        for bird in self.game.birds:
            distance = np.linalg.norm(
                destination[[0, 2]] - bird.position[[0, 2]]
            )
            self.assertGreater(
                distance, PLAYER_RADIUS_3D + ENEMY_RADIUS_3D + 0.20
            )

    def test_random_teleport_is_reproducible_for_equal_seeds(self):
        first = GameSession(seed=812)
        second = GameSession(seed=812)
        current = cell_center_3d(2, 2, height=PLAYER_START_HEIGHT)
        np.testing.assert_allclose(
            first.random_safe_teleport_position(current),
            second.random_safe_teleport_position(current),
        )


class TestBirdMovement(unittest.TestCase):

    def setUp(self):
        self.game = GameSession(seed=42)

    def test_birds_have_three_dimensional_positions(self):
        for bird in self.game.birds:
            self.assertEqual(bird.position.shape, (3,))

    def test_birds_fly_above_the_ground(self):
        for bird in self.game.birds:
            self.assertAlmostEqual(bird.position[1], 0.55)

    def test_birds_move_when_time_advances(self):
        original_positions = [
            bird.position.copy()
            for bird in self.game.birds
        ]

        self.game.update(0.1)

        moved = any(
            np.linalg.norm(bird.position - original) > 0
            for bird, original in zip(
                self.game.birds,
                original_positions
            )
        )

        self.assertTrue(moved)

    def test_bird_wing_animation_changes(self):
        bird = self.game.birds[0]

        first = bird.wing_angle(0.0)
        second = bird.wing_angle(0.1)

        self.assertNotAlmostEqual(first, second)

    def test_bird_heading_is_finite(self):
        for bird in self.game.birds:
            self.assertTrue(np.isfinite(bird.heading()))


class TestAppleCollection(unittest.TestCase):

    def setUp(self):
        self.game = GameSession(seed=42)

    def test_apple_position_is_three_dimensional(self):
        for apple in self.game.apples:
            position = apple.position_at(0.0)
            self.assertEqual(position.shape, (3,))

    def test_apple_bobbing_changes_vertical_position(self):
        apple = self.game.apples[0]

        first = apple.position_at(0.0)
        second = apple.position_at(0.1)

        self.assertNotAlmostEqual(first[1], second[1])

    def test_collecting_apple_increases_score(self):
        apple = self.game.apples[0]

        player_position = apple.position_at(
            self.game.elapsed_time
        )

        collected = self.game.collect_apples(player_position)

        self.assertEqual(len(collected), 1)
        self.assertEqual(self.game.collected_apples, 1)
        self.assertEqual(self.game.score, apple.value)

    def test_collected_apple_cannot_be_collected_twice(self):
        apple = self.game.apples[0]

        player_position = apple.position_at(
            self.game.elapsed_time
        )

        self.game.collect_apples(player_position)
        self.game.collect_apples(player_position)

        self.assertEqual(self.game.collected_apples, 1)
        self.assertEqual(self.game.score, apple.value)

    def test_collect_all_apples_gives_250_points(self):
        for apple in self.game.apples:
            player_position = apple.position_at(
                self.game.elapsed_time
            )

            self.game.collect_apples(player_position)

        self.assertEqual(self.game.collected_apples, 4)
        self.assertTrue(self.game.all_apples_collected)
        self.assertEqual(self.game.score, 250)


class TestLevelProgression(unittest.TestCase):

    def setUp(self):
        self.game = GameSession(seed=42)

    def test_finish_is_locked_before_collecting_apples(self):
        finish_position = cell_center_3d(
            *FINISH_CELL,
            height=PLAYER_START_HEIGHT
        )

        result = self.game.check_finish(finish_position)

        self.assertEqual(result, "incomplete")
        self.assertEqual(self.game.level, 1)

    def test_collecting_all_apples_unlocks_finish(self):
        for apple in self.game.apples:
            self.game.collect_apples(
                apple.position_at(self.game.elapsed_time)
            )

        self.assertTrue(self.game.all_apples_collected)

    def test_completed_level_waits_for_explicit_next_level_action(self):
        for apple in self.game.apples:
            self.game.collect_apples(
                apple.position_at(self.game.elapsed_time)
            )

        finish_position = cell_center_3d(
            *FINISH_CELL,
            height=PLAYER_START_HEIGHT
        )

        result = self.game.check_finish(finish_position)

        old_maze = self.game.maze
        self.assertEqual(result, "completed")
        self.assertEqual(self.game.level, 1)
        self.assertTrue(self.game.level_completed)
        self.assertEqual(self.game.completed_level_number, 1)
        self.assertIs(self.game.maze, old_maze)

        self.assertTrue(self.game.advance_to_next_level())
        self.assertEqual(self.game.level, 2)
        self.assertFalse(self.game.level_completed)
        self.assertIsNot(self.game.maze, old_maze)

    def test_cannot_advance_before_level_is_completed(self):
        self.assertFalse(self.game.advance_to_next_level())
        self.assertEqual(self.game.level, 1)

    def test_completed_level_freezes_timer_and_birds(self):
        for apple in self.game.apples:
            self.game.collect_apples(apple.position_at(self.game.elapsed_time))
        finish_position = cell_center_3d(
            *FINISH_CELL, height=PLAYER_START_HEIGHT
        )
        self.game.check_finish(finish_position)

        old_elapsed = self.game.elapsed_time
        old_positions = [bird.position.copy() for bird in self.game.birds]
        self.game.update(1.0)

        self.assertEqual(self.game.elapsed_time, old_elapsed)
        for bird, old_position in zip(self.game.birds, old_positions):
            np.testing.assert_array_equal(bird.position, old_position)

    def test_score_persists_between_levels(self):
        for apple in self.game.apples:
            self.game.collect_apples(
                apple.position_at(self.game.elapsed_time)
            )

        old_score = self.game.score

        finish_position = cell_center_3d(
            *FINISH_CELL,
            height=PLAYER_START_HEIGHT
        )

        self.game.check_finish(finish_position)

        self.assertEqual(self.game.score, old_score)
        self.assertTrue(self.game.advance_to_next_level())
        self.assertEqual(self.game.score, old_score)

    def test_new_level_generates_new_objects(self):
        old_maze = self.game.maze

        for apple in self.game.apples:
            self.game.collect_apples(
                apple.position_at(self.game.elapsed_time)
            )

        finish_position = cell_center_3d(
            *FINISH_CELL,
            height=PLAYER_START_HEIGHT
        )

        self.game.check_finish(finish_position)
        self.assertIs(self.game.maze, old_maze)
        self.assertTrue(self.game.advance_to_next_level())

        self.assertEqual(len(self.game.apples), 4)
        self.assertEqual(len(self.game.water_holes), 9)
        self.assertEqual(len(self.game.birds), 4)

        # New maze should be generated.
        self.assertIsNot(self.game.maze, old_maze)

    def test_bird_count_is_capped_at_eight(self):
        self.game.level = 20
        self.game.generate_birds()

        self.assertEqual(len(self.game.birds), 8)

    def test_restart_resets_level_and_score(self):
        self.game.score = 350
        self.game.level = 4

        self.game.restart()

        self.assertEqual(self.game.score, 0)
        self.assertEqual(self.game.level, 1)
        self.assertEqual(self.game.collected_apples, 0)
        self.assertFalse(self.game.level_completed)

    def test_timer_advances_and_resets_on_new_level(self):
        self.game.update(2.5)

        self.assertAlmostEqual(
            self.game.elapsed_time,
            2.5
        )

        self.game.generate_level()

        self.assertEqual(self.game.elapsed_time, 0.0)


if __name__ == "__main__":
    unittest.main()