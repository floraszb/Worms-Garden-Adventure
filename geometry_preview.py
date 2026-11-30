
import pygame
import numpy as np

from graphics.mesh import create_cube, create_ground_plane, transform_mesh
from graphics.transforms import translation


WIDTH = 900
HEIGHT = 650

BACKGROUND = (17, 21, 32)
GROUND_COLOR = (75, 160, 115)
CUBE_COLOR = (100, 190, 255)


def project_preview(point):
    """
    Temporary axonometric projection.

    This is for inspecting geometry before implementing
    the real camera in Milestone 4.
    """

    x, y, z = point

    screen_x = WIDTH / 2 + (x - z) * 50 * 0.707
    screen_y = HEIGHT / 2 + (x + z) * 50 * 0.354 - y * 50

    return int(screen_x), int(screen_y)


def draw_wireframe(screen, mesh, vertices, color, thickness=2):
    """Draw all mesh edges using their transformed positions."""

    for edge in mesh.edges:
        start_index, end_index = edge

        start = project_preview(vertices[start_index])
        end = project_preview(vertices[end_index])

        pygame.draw.line(
            screen,
            color,
            start,
            end,
            thickness
        )


def main():
    pygame.init()

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Worm's Garden Adventure 3D - M3 Geometry")

    clock = pygame.time.Clock()

    # Create our reusable meshes.
    cube = create_cube()
    ground = create_ground_plane(6.0, 6.0)

    # Place the cube on the ground.
    cube_matrix = translation(0.0, 0.5, 0.0)

    # Transform both meshes into world space.
    cube_world = transform_mesh(cube, cube_matrix)
    ground_world = ground.vertices.copy()

    running = True

    while running:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        screen.fill(BACKGROUND)

        # Draw the ground first.
        draw_wireframe(
            screen,
            ground,
            ground_world,
            GROUND_COLOR,
            2
        )

        # Draw the cube on top.
        draw_wireframe(
            screen,
            cube,
            cube_world,
            CUBE_COLOR,
            3
        )

        pygame.display.flip()

        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
