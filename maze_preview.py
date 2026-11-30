
import inspect
import random
import time

import numpy as np
import pygame

from world.maze import generate_maze
from graphics.maze_renderer import render_maze

from physics.movement import (
    create_player_position,
    movement_direction,
    move_player
)

from world.maze3d import maze_to_wall_boxes


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720

RENDER_WIDTH = 640
RENDER_HEIGHT = 480

MAZE_COLS = 10
MAZE_ROWS = 10
MAZE_SEED = 42

FOCAL_LENGTH = 520
ORTHO_SCALE = 48

CAMERA_DISTANCE = 16.0
CAMERA_HEIGHT = 8.0

BACKGROUND = (17, 21, 32)
WHITE = (240, 240, 240)
GREEN = (100, 220, 130)


# ---------------------------------------------------------
# MAZE CREATION
# ---------------------------------------------------------

def create_preview_maze():
    """
    Create a deterministic 10x10 maze using the existing
    maze generator.

    Parameter names are inspected so the preview can work
    with common generator signatures.
    """
    random.seed(MAZE_SEED)
    np.random.seed(MAZE_SEED)

    signature = inspect.signature(generate_maze)

    values = {
        "cols": MAZE_COLS,
        "columns": MAZE_COLS,
        "width": MAZE_COLS,
        "rows": MAZE_ROWS,
        "height": MAZE_ROWS,
        "seed": MAZE_SEED
    }

    args = []
    kwargs = {}

    for parameter in signature.parameters.values():

        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            continue

        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            continue

        if parameter.name in values:

            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                args.append(values[parameter.name])
            else:
                kwargs[parameter.name] = values[parameter.name]

        elif parameter.default == inspect.Parameter.empty:
            raise TypeError(
                f"Cannot automatically provide required maze "
                f"parameter: {parameter.name}"
            )

    return generate_maze(*args, **kwargs)


# ==========================================
# M8 - PLAYER AND COLLISION INITIALIZATION
# ==========================================

# Convert the maze into collision wall boxes.
wall_boxes = maze_to_wall_boxes(maze)

# Place the player at the original starting cell.
player_position = create_player_position()

# ---------------------------------------------------------
# CAMERA
# ---------------------------------------------------------

def calculate_camera_position(target, yaw, distance, height):
    """Orbit the camera around the maze center."""
    return target + np.array([
        np.sin(yaw) * distance,
        height,
        -np.cos(yaw) * distance
    ])


# ---------------------------------------------------------
# PYGAME INITIALIZATION
# ---------------------------------------------------------

def main():

    pygame.init()

    screen = pygame.display.set_mode(
        (WINDOW_WIDTH, WINDOW_HEIGHT),
        pygame.RESIZABLE
    )

    pygame.display.set_caption(
        "Worm's Garden Adventure 3D - Maze Renderer"
    )

    clock = pygame.time.Clock()

    font = pygame.font.SysFont("consolas", 20)
    small_font = pygame.font.SysFont("consolas", 15)

    maze = create_preview_maze()

    rows = len(maze)
    cols = len(maze[0])

    target = np.array([
        cols / 2,
        0.0,
        rows / 2
    ], dtype=float)

    yaw = 0.0
    camera_height = CAMERA_HEIGHT
    distance = CAMERA_DISTANCE

    projection = "perspective"

    running = True

    # -----------------------------------------------------
    # MAIN LOOP
    # -----------------------------------------------------

    while running:

        dt = min(clock.tick(30) / 1000.0, 0.05)

        # ==========================================
        # M8 - PLAYER MOVEMENT
        # ==========================================

        keys = pygame.key.get_pressed()

        direction = movement_direction(keys, pygame)

        player_position = move_player(
            player_position,
            direction,
            dt,
            wall_boxes
        )

        # -------------------------------------------------
        # EVENTS
        # -------------------------------------------------

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_p:
                    projection = (
                        "orthographic"
                        if projection == "perspective"
                        else "perspective"
                    )

                elif event.key == pygame.K_r:
                    yaw = 0.0
                    camera_height = CAMERA_HEIGHT
                    distance = CAMERA_DISTANCE

            elif event.type == pygame.MOUSEWHEEL:

                distance -= event.y * 0.8
                distance = float(np.clip(distance, 5.0, 35.0))

        # -------------------------------------------------
        # CONTINUOUS CAMERA INPUT
        # -------------------------------------------------

        keys = pygame.key.get_pressed()

        if keys[pygame.K_LEFT]:
            yaw -= 1.2 * dt

        if keys[pygame.K_RIGHT]:
            yaw += 1.2 * dt

        if keys[pygame.K_UP]:
            camera_height += 5.0 * dt

        if keys[pygame.K_DOWN]:
            camera_height -= 5.0 * dt

        camera_height = float(
            np.clip(camera_height, 2.0, 18.0)
        )

        # -------------------------------------------------
        # CAMERA POSITION
        # -------------------------------------------------

        camera_position = calculate_camera_position(
            target,
            yaw,
            distance,
            camera_height
        )

        # -------------------------------------------------
        # SOFTWARE RENDERING
        # -------------------------------------------------

        render_start = time.perf_counter()

        image, depth_buffer = render_maze(
            maze,
            width=RENDER_WIDTH,
            height=RENDER_HEIGHT,
            camera_position=camera_position,
            target=target,
            focal_length=FOCAL_LENGTH,
            projection=projection,
            ortho_scale=ORTHO_SCALE
        )

        render_time_ms = (
            time.perf_counter() - render_start
        ) * 1000.0

        # -------------------------------------------------
        # DISPLAY THE NUMPY FRAMEBUFFER
        # -------------------------------------------------

        image = np.ascontiguousarray(image, dtype=np.uint8)

        frame = pygame.image.frombuffer(
            image.tobytes(),
            (RENDER_WIDTH, RENDER_HEIGHT),
            "RGB"
        )

        window_width, window_height = screen.get_size()

        # Preserve the framebuffer's aspect ratio.
        scale = min(
            window_width / RENDER_WIDTH,
            window_height / RENDER_HEIGHT
        )

        display_width = int(RENDER_WIDTH * scale)
        display_height = int(RENDER_HEIGHT * scale)

        frame = pygame.transform.smoothscale(
            frame,
            (display_width, display_height)
        )

        screen.fill(BACKGROUND)

        screen.blit(
            frame,
            (
                (window_width - display_width) // 2,
                (window_height - display_height) // 2
            )
        )

        # -------------------------------------------------
        # HUD
        # -------------------------------------------------

        projection_label = font.render(
            f"PROJECTION: {projection.upper()}",
            True,
            GREEN
        )

        screen.blit(projection_label, (15, 12))

        render_label = small_font.render(
            f"Framebuffer: {RENDER_WIDTH}x{RENDER_HEIGHT}  "
            f"Render: {render_time_ms:.1f} ms",
            True,
            WHITE
        )

        screen.blit(render_label, (15, 42))

        maze_label = small_font.render(
            f"Maze: {cols}x{rows}  Seed: {MAZE_SEED}",
            True,
            WHITE
        )

        screen.blit(maze_label, (15, 64))

        instructions = [
            "ARROWS: Orbit / adjust camera height",
            "MOUSE WHEEL: Zoom",
            "P: Switch projection",
            "R: Reset camera",
            "ESC: Exit"
        ]

        for index, instruction in enumerate(instructions):
            text_surface = small_font.render(
                instruction,
                True,
                WHITE
            )

            screen.blit(
                text_surface,
                (15, window_height - 110 + index * 19)
            )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
