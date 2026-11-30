import numpy as np


def water_collision(
    player_position,
    player_radius,
    water_position,
    water_radius,
    safe_clearance=0.08
):
    """
    Detect collision with a ground-level water hazard.

    The worm is vulnerable when its feet are at or
    below the specified safe clearance.

    Horizontal overlap is checked in the X/Z plane.
    """

    player_position = np.asarray(
        player_position,
        dtype=float
    )

    water_position = np.asarray(
        water_position,
        dtype=float
    )

    player_feet = player_position[1] - player_radius

    # A sufficiently high jump avoids the water.
    if player_feet > safe_clearance:
        return False

    dx = player_position[0] - water_position[0]
    dz = player_position[2] - water_position[2]

    combined_radius = player_radius + water_radius

    return (
        dx * dx + dz * dz
        < combined_radius * combined_radius
    )


def bird_collision(
    player_position,
    player_radius,
    bird_position,
    bird_radius
):
    """
    Detect collision between the worm and a bird.

    This uses spherical collision in all three
    dimensions, allowing vertical separation.
    """

    player_position = np.asarray(
        player_position,
        dtype=float
    )

    bird_position = np.asarray(
        bird_position,
        dtype=float
    )

    difference = player_position - bird_position

    distance_squared = np.dot(
        difference,
        difference
    )

    combined_radius = player_radius + bird_radius

    return distance_squared < combined_radius ** 2