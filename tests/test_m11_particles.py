import unittest
import numpy as np

from graphics.particles import ParticleSystem3D, MAX_PARTICLES


class TestParticleSystem3D(unittest.TestCase):
    def setUp(self):
        self.system = ParticleSystem3D(seed=123)

    def test_spark_has_three_dimensional_position_and_velocity(self):
        self.system.create_spark([1.0, 0.5, 2.0])
        particle = self.system.particles[0]
        self.assertEqual(particle["pos"].shape, (3,))
        self.assertEqual(particle["vel"].shape, (3,))

    def test_spark_keeps_original_particle_fields(self):
        self.system.create_spark([1.0, 0.5, 2.0])
        particle = self.system.particles[0]
        self.assertEqual(
            set(particle),
            {"pos", "vel", "life", "max_life", "size", "color"},
        )

    def test_firework_creates_many_particles(self):
        self.system.create_firework([1.0, 0.5, 2.0])
        self.assertGreaterEqual(len(self.system), 70)
        self.assertLessEqual(len(self.system), 110)

    def test_particle_count_never_exceeds_limit(self):
        system = ParticleSystem3D(max_particles=25, seed=4)
        for _ in range(5):
            system.create_firework([0.0, 0.5, 0.0])
        self.assertEqual(len(system), 25)

    def test_particles_update_position_and_lifetime(self):
        self.system.create_spark([0.0, 1.0, 0.0])
        particle = self.system.particles[0]
        old_position = particle["pos"].copy()
        old_life = particle["life"]
        self.system.update(0.1)
        self.assertFalse(np.allclose(particle["pos"], old_position))
        self.assertAlmostEqual(particle["life"], old_life - 0.1)

    def test_gravity_changes_vertical_velocity(self):
        self.system.create_spark([0.0, 1.0, 0.0])
        particle = self.system.particles[0]
        old_vertical_velocity = particle["vel"][1]
        self.system.update(0.1)
        self.assertLess(particle["vel"][1], old_vertical_velocity)

    def test_expired_particles_are_removed(self):
        self.system.create_spark([0.0, 1.0, 0.0])
        self.system.particles[0]["life"] = 0.01
        self.system.update(0.02)
        self.assertEqual(len(self.system), 0)

    def test_zero_dt_does_not_change_particles(self):
        self.system.create_spark([0.0, 1.0, 0.0])
        particle = self.system.particles[0]
        old_position = particle["pos"].copy()
        old_life = particle["life"]
        self.system.update(0.0)
        np.testing.assert_array_equal(particle["pos"], old_position)
        self.assertEqual(particle["life"], old_life)

    def test_clear_removes_every_particle(self):
        self.system.create_firework([0.0, 1.0, 0.0])
        self.system.clear()
        self.assertEqual(len(self.system), 0)

    def test_invalid_position_is_rejected(self):
        with self.assertRaises(ValueError):
            self.system.create_spark([1.0, 2.0])

    def test_negative_dt_is_rejected(self):
        with self.assertRaises(ValueError):
            self.system.update(-0.1)

    def test_default_capacity_matches_original_game(self):
        self.assertEqual(MAX_PARTICLES, 250)
        self.assertEqual(self.system.max_particles, 250)


if __name__ == "__main__":
    unittest.main()
