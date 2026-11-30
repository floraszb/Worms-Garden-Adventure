class JumpController:
    """
    Physics-based vertical jumping.

    The player's vertical position is represented
    by the center of the worm's spherical body.

    Uses semi-implicit Euler integration with small
    substeps for stable movement.
    """

    def __init__(
        self,
        ground_height=0.22,
        gravity=10.0,
        jump_speed=3.2,
        cooldown=0.65
    ):
        self.ground_height = float(ground_height)
        self.height = float(ground_height)

        self.gravity = float(gravity)
        self.jump_speed = float(jump_speed)

        self.cooldown = float(cooldown)
        self.cooldown_remaining = 0.0

        self.vertical_speed = 0.0

    @property
    def is_grounded(self):
        return (
            self.height <= self.ground_height + 1e-8
            and self.vertical_speed <= 0.0
        )

    @property
    def is_airborne(self):
        return not self.is_grounded

    def start_jump(self):
        """
        Start a jump only when grounded and
        the cooldown has expired.
        """

        if not self.is_grounded:
            return False

        if self.cooldown_remaining > 0.0:
            return False

        self.vertical_speed = self.jump_speed
        self.cooldown_remaining = self.cooldown

        return True

    def update(self, dt):
        """
        Update the vertical physics.

        Returns the new vertical world coordinate.
        """

        if dt < 0:
            raise ValueError("Delta time cannot be negative.")

        self.cooldown_remaining = max(
            0.0,
            self.cooldown_remaining - dt
        )

        if self.is_grounded:
            self.height = self.ground_height
            self.vertical_speed = 0.0
            return self.height

        if dt == 0:
            return self.height

        # Use small steps to improve stability.
        step_count = max(1, int(dt / (1.0 / 120.0)) + 1)
        step_dt = dt / step_count

        for _ in range(step_count):

            self.vertical_speed -= self.gravity * step_dt
            self.height += self.vertical_speed * step_dt

            # Land on the ground.
            if self.height <= self.ground_height:
                self.height = self.ground_height
                self.vertical_speed = 0.0
                break

        return self.height

    def reset(self):
        """Return the player to the grounded state."""

        self.height = self.ground_height
        self.vertical_speed = 0.0
        self.cooldown_remaining = 0.0