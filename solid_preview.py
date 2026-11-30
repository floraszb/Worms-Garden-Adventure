
import math
import pygame
import numpy as np

from graphics.mesh import create_cube, transform_mesh
from graphics.transforms import translation
from graphics.camera import (
    world_to_camera,
    perspective_project,
    orthographic_project,
)
from graphics.rasterizer import (
    create_frame,
    rasterize_triangle,
    clip_triangle_near,
)

WIDTH = 900
HEIGHT = 650
NEAR = 0.1

BACKGROUND = (17, 21, 32)

FACE_COLORS = [
    (210, 90, 90),
    (180, 70, 70),
    (80, 150, 220),
    (60, 120, 190),
    (100, 190, 120),
    (70, 160, 100),
    (220, 180, 80),
    (190, 145, 60),
    (160, 110, 210),
    (130, 80, 180),
    (80, 190, 190),
    (60, 150, 160),
]


def render_cube(cube, vertices, eye, target, perspective):
    image, depth_buffer = create_frame(
        WIDTH,
        HEIGHT,
        BACKGROUND
    )

    # Convert all cube vertices to camera space.
    camera_vertices = [
        world_to_camera(vertex, eye, target)
        for vertex in vertices
    ]

    for triangle_index, triangle_indices in enumerate(cube.triangles):
        triangle = [
            camera_vertices[index]
            for index in triangle_indices
        ]

        # Clip against the near plane before projection.
        clipped_triangles = clip_triangle_near(
            triangle,
            near=NEAR
        )

        for clipped_triangle in clipped_triangles:
            projected = []

            for point in clipped_triangle:
                if perspective:
                    screen_point = perspective_project(
                        point,
                        WIDTH,
                        HEIGHT,
                        fov_y_deg=65,
                        near=NEAR
                    )
                else:
                    screen_point = orthographic_project(
                        point,
                        WIDTH,
                        HEIGHT,
                        pixels_per_unit=180,
                        near=NEAR
                    )

                if screen_point is not None:
                    projected.append(screen_point)

            if len(projected) == 3:
                rasterize_triangle(
                    image,
                    depth_buffer,
                    projected,
                    FACE_COLORS[triangle_index]
                )

    return image


def main():
    pygame.init()

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption(
        "Worm's Garden Adventure 3D - M5 Solid Cube"
    )

    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 20)

    cube = create_cube()

    cube_world = transform_mesh(
        cube,
        translation(0, 0, 0)
    )

    target = np.array([0.0, 0.0, 0.0])

    angle = 0.0
    elevation = 0.35
    distance = 4.0
    perspective = True

    running = True

    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p:
                    perspective = not perspective

            # Mouse-wheel zoom.
            if event.type == pygame.MOUSEWHEEL:
                distance -= event.y * 0.4

        keys = pygame.key.get_pressed()

        if keys[pygame.K_LEFT]:
            angle -= 1.5 * dt
        if keys[pygame.K_RIGHT]:
            angle += 1.5 * dt
        if keys[pygame.K_UP]:
            elevation += 1.0 * dt
        if keys[pygame.K_DOWN]:
            elevation -= 1.0 * dt

        elevation = max(-1.2, min(1.2, elevation))
        distance = max(2.0, min(10.0, distance))

        horizontal_distance = distance * math.cos(elevation)

        eye = np.array([
            horizontal_distance * math.sin(angle),
            distance * math.sin(elevation),
            -horizontal_distance * math.cos(angle)
        ])

        image = render_cube(
            cube,
            cube_world,
            eye,
            target,
            perspective
        )

        # NumPy image layout is (height, width, channels).
        # Pygame surfarray expects (width, height, channels).
        surface = pygame.surfarray.make_surface(
            np.transpose(image, (1, 0, 2))
        )

        screen.blit(surface, (0, 0))

        projection_name = (
            "Perspective" if perspective else "Orthographic"
        )

        instructions = [
            f"Projection: {projection_name} (P)",
            "Left / Right: orbit",
            "Up / Down: elevation",
            "Mouse wheel: zoom",
            f"Camera: {np.round(eye, 2)}"
        ]

        for index, line in enumerate(instructions):
            text = font.render(line, True, (240, 240, 250))
            screen.blit(text, (20, 20 + index * 28))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
