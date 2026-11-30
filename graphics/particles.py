"""Small CPU-side 3D particle system for Worm's Garden Adventure."""

import math
import random

import numpy as np


MAX_PARTICLES = 250
SPARK_INTERVAL = 0.015
PARTICLE_GRAVITY = np.array([0.0, -4.0, 0.0], dtype=float)
PARTICLE_DAMPING = 0.97
REFERENCE_FPS = 60.0

FIREWORK_COLORS = (
    (40, 140, 255),
    (255, 80, 150),
    (170, 70, 255),
)


class ParticleSystem3D:
    """Bounded 3D spark and firework particle system.

    Each particle preserves the starter game's data fields:
    pos, vel, life, max_life, size, and color. Positions and
    velocities are three-component NumPy vectors in world space.
    """

    def __init__(self, max_particles=MAX_PARTICLES, seed=None):
        if max_particles < 1:
            raise ValueError("max_particles must be at least 1")
        self.max_particles = int(max_particles)
        self.particles = []
        self.rng = random.Random(seed)

    @staticmethod
    def _as_position(position):
        result = np.asarray(position, dtype=float)
        if result.shape != (3,):
            raise ValueError("Particle position must have exactly 3 coordinates")
        if not np.all(np.isfinite(result)):
            raise ValueError("Particle position must be finite")
        return result.copy()

    def _random_direction(self):
        """Uniform random direction on the unit sphere."""
        azimuth = self.rng.uniform(0.0, 2.0 * math.pi)
        vertical = self.rng.uniform(-1.0, 1.0)
        horizontal = math.sqrt(max(0.0, 1.0 - vertical * vertical))
        return np.array(
            [
                horizontal * math.cos(azimuth),
                vertical,
                horizontal * math.sin(azimuth),
            ],
            dtype=float,
        )

    def _add(self, particle):
        self.particles.append(particle)
        overflow = len(self.particles) - self.max_particles
        if overflow > 0:
            del self.particles[:overflow]

    def create_spark(self, position):
        """Create one short-lived spark, with speed converted from px/s."""
        origin = self._as_position(position)
        speed = self.rng.uniform(30.0, 150.0) / 50.0
        life = self.rng.uniform(0.4, 1.0)

        self._add(
            {
                "pos": origin,
                "vel": self._random_direction() * speed,
                "life": life,
                "max_life": 1.0,
                "size": self.rng.randint(2, 4),
                "color": (255, 180, 30),
            }
        )

    def create_firework(self, position):
        """Create a 3D burst of 70–110 particles at a world position."""
        origin = self._as_position(position)
        count = self.rng.randint(70, 110)

        for _ in range(count):
            speed = self.rng.uniform(100.0, 350.0) / 50.0
            life = self.rng.uniform(0.8, 1.6)
            self._add(
                {
                    "pos": origin.copy(),
                    "vel": self._random_direction() * speed,
                    "life": life,
                    "max_life": life,
                    "size": self.rng.randint(2, 5),
                    "color": self.rng.choice(FIREWORK_COLORS),
                }
            )

    def update(self, dt):
        """Advance particles using frame-rate-independent integration."""
        if dt < 0:
            raise ValueError("Delta time cannot be negative")
        if dt == 0 or not self.particles:
            return

        alive = []
        damping_factor = PARTICLE_DAMPING ** (dt * REFERENCE_FPS)

        for particle in self.particles:
            particle["vel"] += PARTICLE_GRAVITY * dt
            particle["pos"] += particle["vel"] * dt
            particle["vel"] *= damping_factor
            particle["life"] -= dt

            if particle["life"] > 0.0:
                alive.append(particle)

        self.particles = alive

    def clear(self):
        """Remove all particles, for level/run reset cleanup."""
        self.particles.clear()

    def __len__(self):
        return len(self.particles)
