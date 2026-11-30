import math

import pygame

import numpy as np


from graphics.mesh import create_cube, transform_mesh

from graphics.transforms import translation

from graphics.camera import (

    world_to_camera,

    perspective_project,

    orthographic_project,

    clip_line_near,

)


WIDTH = 900

HEIGHT = 650


BACKGROUND = (17, 21, 32)

CUBE_COLOR = (100, 190, 255)

TEXT_COLOR = (235, 240, 250)


NEAR = 0.1


def project_point(point, eye, target, perspective):

    camera_point = world_to_camera(point, eye, target)

    if perspective:

        result = perspective_project(

            camera_point,

            WIDTH,

            HEIGHT,

            fov_y_deg=65,

            near=NEAR

        )

    else:

        result = orthographic_project(

            camera_point,

            WIDTH,

            HEIGHT,

            pixels_per_unit=140,

            near=NEAR

        )

    if result is None:

        return None

    return int(result[0]), int(result[1])


def draw_cube(screen, cube, vertices, eye, target, perspective):

    for edge in cube.edges:

        start_index, end_index = edge

        start_camera = world_to_camera(

            vertices[start_index], eye, target

        )

        end_camera = world_to_camera(

            vertices[end_index], eye, target

        )

        clipped = clip_line_near(

            start_camera,

            end_camera,

            near=NEAR

        )

        if clipped is None:

            continue

        start_camera, end_camera = clipped

        if perspective:

            start = perspective_project(

                start_camera, WIDTH, HEIGHT, near=NEAR

            )

            end = perspective_project(

                end_camera, WIDTH, HEIGHT, near=NEAR

            )

        else:

            start = orthographic_project(

                start_camera, WIDTH, HEIGHT, near=NEAR

            )

            end = orthographic_project(

                end_camera, WIDTH, HEIGHT, near=NEAR

            )

        if start is None or end is None:

            continue

        pygame.draw.line(

            screen,

            CUBE_COLOR,

            (int(start[0]), int(start[1])),

            (int(end[0]), int(end[1])),

            3

        )


def main():

    pygame.init()

    screen = pygame.display.set_mode((WIDTH, HEIGHT))

    pygame.display.set_caption(

        "Worm's Garden Adventure 3D - M4 Camera"

    )

    clock = pygame.time.Clock()

    font = pygame.font.SysFont("consolas", 20)

    cube = create_cube()

    # Place the cube at the world origin.

    cube_matrix = translation(0, 0, 0)

    cube_world = transform_mesh(cube, cube_matrix)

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

            if event.type == pygame.MOUSEWHEEL:

                distance -= event.y * 0.3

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

        # Calculate the camera position on an orbit around the cube.

        horizontal_distance = distance * math.cos(elevation)

        eye = np.array([

            target[0] + horizontal_distance * math.sin(angle),

            target[1] + distance * math.sin(elevation),

            target[2] - horizontal_distance * math.cos(angle)

        ])

        screen.fill(BACKGROUND)

        draw_cube(

            screen,

            cube,

            cube_world,

            eye,

            target,

            perspective

        )

        projection_name = (

            "Perspective" if perspective else "Orthographic"

        )

        instructions = [

            f"Projection: {projection_name} (P to switch)",

            "Left / Right: orbit",

            "Up / Down: change camera elevation",

            "Mouse wheel: zoom",

            f"Camera position: {np.round(eye, 2)}"

        ]

        for index, line in enumerate(instructions):

            text_surface = font.render(

                line, True, TEXT_COLOR

            )

            screen.blit(text_surface, (20, 20 + index * 28))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":

    main()