import math
import time

import numpy as np
import pygame

from graphics.maze_renderer import render_maze
from graphics.particles import ParticleSystem3D, SPARK_INTERVAL
from config import CELL
from game.state import GameSession
from physics.movement import (
    create_player_position,
    movement_direction,
    move_player,
)
from physics.jumping import JumpController


# =========================================================
# DISPLAY AND RENDER SETTINGS
# =========================================================

WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 800

# Temporary debugging framebuffer. The current Python
# software renderer is expensive, so keep this modest until
# the rasterizer is optimized. The window scales this image
# while preserving its aspect ratio.
RENDER_WIDTH = 413
RENDER_HEIGHT = 300

# M11 quality modes. Heights are intentionally selectable because
# renderer cost grows with pixel count. FAST also offers a practical
# default for this CPU software renderer.
QUALITY_PRESETS = {
    "FAST": 300,
    "BALANCED": 420,
    "HIGH": 700,
    "NATIVE": None,
}
QUALITY_ORDER = ["FAST", "BALANCED", "HIGH", "NATIVE"]
DEFAULT_QUALITY = "FAST"

FOCAL_LENGTH = 420.0
ORTHO_SCALE = 13.0
NEAR_PLANE = 0.1

CAMERA_DISTANCE = 23.0
CAMERA_HEIGHT = 16.0
CAMERA_YAW_STEP = 0.12
CAMERA_HEIGHT_STEP = 1.0
ZOOM_STEP = 1.5

BACKGROUND = (17, 21, 32)
WHITE = (240, 240, 240)
GREEN = (100, 220, 130)
RED = (235, 65, 75)
GOLD = (255, 190, 45)
BLUE = (40, 145, 225)
DARK_BIRD = (25, 29, 42)


# =========================================================
# CAMERA AND PROJECTION HELPERS
# =========================================================

def normalize(vector):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if length < 1e-10:
        return np.zeros_like(vector)
    return vector / length


def calculate_camera_position(target, yaw, distance, height):
    """Place the camera on an orbit around the maze center."""
    return np.asarray(target, dtype=float) + np.array(
        [
            math.sin(yaw) * distance,
            height,
            -math.cos(yaw) * distance,
        ],
        dtype=float,
    )


def camera_basis(eye, target):
    """Use the same positive-camera-Z convention as the renderer."""
    forward = normalize(np.asarray(target) - np.asarray(eye))
    world_up = np.array([0.0, 1.0, 0.0])
    right = normalize(np.cross(world_up, forward))
    up = normalize(np.cross(forward, right))
    return right, up, forward


def project_world_position(
    position,
    eye,
    target,
    projection,
    width,
    height,
):
    """Project a 3D point using the renderer's camera convention.

    The final Y flip matches the vertically flipped framebuffer
    used below to correct the upside-down preview image.
    """
    right, up, forward = camera_basis(eye, target)
    relative = np.asarray(position, dtype=float) - np.asarray(eye, dtype=float)

    camera_x = float(np.dot(relative, right))
    camera_y = float(np.dot(relative, up))
    camera_z = float(np.dot(relative, forward))

    if camera_z <= NEAR_PLANE:
        return None

    if projection == "perspective":
        screen_x = width * 0.5 + FOCAL_LENGTH * camera_x / camera_z
        screen_y = height * 0.5 - FOCAL_LENGTH * camera_y / camera_z
    else:
        screen_x = width * 0.5 + ORTHO_SCALE * camera_x
        screen_y = height * 0.5 - ORTHO_SCALE * camera_y

    # The maze framebuffer from the current preview is upside down.
    screen_y = height - 1 - screen_y

    return int(round(screen_x)), int(round(screen_y)), camera_z


# =========================================================
# DEBUG OBJECT DRAWING
# =========================================================

def marker_is_visible(screen_position, camera_depth, world_radius, depth_buffer):
    """Avoid drawing a marker when its center is hidden by a wall."""
    x, y, _ = screen_position

    if not (0 <= x < RENDER_WIDTH and 0 <= y < RENDER_HEIGHT):
        return False

    if depth_buffer is None:
        return True

    try:
        nearest_depth = float(depth_buffer[y, x])
    except (IndexError, TypeError):
        return True

    # Approximate the nearest point of the marker toward the camera.
    marker_front_depth = camera_depth - world_radius
    return not math.isfinite(nearest_depth) or marker_front_depth <= nearest_depth + 0.03


def projected_radius(world_radius, camera_depth, projection):
    if projection == "perspective":
        return max(2, int(FOCAL_LENGTH * world_radius / max(camera_depth, NEAR_PLANE)))
    return max(2, int(ORTHO_SCALE * world_radius))


def draw_world_marker(
    surface,
    position,
    radius,
    color,
    eye,
    target,
    projection,
    depth_buffer,
    outline=(20, 25, 30),
):
    projected = project_world_position(
        position,
        eye,
        target,
        projection,
        RENDER_WIDTH,
        RENDER_HEIGHT,
    )

    if projected is None:
        return None

    if not marker_is_visible(projected, projected[2], radius, depth_buffer):
        return None

    x, y, camera_depth = projected
    pixel_radius = projected_radius(radius, camera_depth, projection)

    pygame.draw.circle(surface, outline, (x, y), pixel_radius + 1)
    pygame.draw.circle(surface, color, (x, y), pixel_radius)

    highlight_radius = max(1, pixel_radius // 3)
    pygame.draw.circle(
        surface,
        tuple(min(255, int(channel * 1.25)) for channel in color),
        (x - max(1, pixel_radius // 3), y - max(1, pixel_radius // 3)),
        highlight_radius,
    )

    return x, y, pixel_radius


def draw_game_objects(
    surface,
    game,
    player_position,
    player_heading,
    eye,
    target,
    projection,
    depth_buffer,
):
    """Draw temporary depth-tested gameplay markers over the maze.

    These are diagnostic billboard markers, not the final 3D meshes.
    They let us verify positions, animation and gameplay integration
    before implementing the required low-polygon character/object meshes.
    """

    # Water hazards.
    for hole in game.water_holes:
        projected = project_world_position(
            hole.position + np.array([0.0, 0.015, 0.0]),
            eye,
            target,
            projection,
            RENDER_WIDTH,
            RENDER_HEIGHT,
        )
        if projected is None:
            continue
        x, y, z = projected
        if not marker_is_visible(projected, z, 0.18, depth_buffer):
            continue
        radius = projected_radius(0.25, z, projection)
        pygame.draw.ellipse(
            surface,
            (5, 35, 75),
            (x - radius, y - max(2, radius // 2), 2 * radius, max(4, radius)),
        )
        pygame.draw.ellipse(
            surface,
            BLUE,
            (x - radius // 2, y - max(1, radius // 4), radius, max(2, radius // 2)),
            1,
        )

    # Apples: the same bobbed world position is used by collection logic.
    for apple in game.apples:
        if apple.collected:
            continue
        color = RED if apple.kind == "silver" else GOLD
        marker = draw_world_marker(
            surface,
            apple.position_at(game.elapsed_time),
            apple.radius,
            color,
            eye,
            target,
            projection,
            depth_buffer,
        )
        if marker is not None:
            x, y, radius = marker
            pygame.draw.line(
                surface,
                (100, 65, 35),
                (x, y - radius),
                (x + 1, y - radius - max(2, radius // 2)),
                max(1, radius // 5),
            )

    # Birds: body marker and animated wings.
    for bird in game.birds:
        marker = draw_world_marker(
            surface,
            bird.position,
            0.20,
            DARK_BIRD,
            eye,
            target,
            projection,
            depth_buffer,
            outline=(5, 8, 15),
        )
        if marker is not None:
            x, y, radius = marker
            wing = math.sin(bird.wing_angle(game.elapsed_time))
            wing_span = max(3, int(radius * 1.6))
            wing_lift = int(wing * max(2, radius * 0.8))
            pygame.draw.line(
                surface,
                (80, 90, 110),
                (x - wing_span, y - wing_lift),
                (x, y),
                max(1, radius // 3),
            )
            pygame.draw.line(
                surface,
                (80, 90, 110),
                (x, y),
                (x + wing_span, y + wing_lift),
                max(1, radius // 3),
            )

    # Worm: four simple spherical markers aligned with its heading.
    heading = np.asarray(player_heading, dtype=float)
    if np.linalg.norm(heading[[0, 2]]) < 1e-8:
        heading = np.array([1.0, 0.0, 0.0])
    else:
        heading = normalize(np.array([heading[0], 0.0, heading[2]]))

    worm_colors = [
        (35, 125, 35),
        (45, 155, 45),
        (55, 175, 50),
        (75, 195, 65),
    ]
    worm_radii = [0.14, 0.15, 0.16, 0.20]

    for index, (color, radius) in enumerate(zip(worm_colors, worm_radii)):
        segment_position = np.asarray(player_position, dtype=float) - heading * (0.17 * (3 - index))
        draw_world_marker(
            surface,
            segment_position,
            radius,
            color,
            eye,
            target,
            projection,
            depth_buffer,
            outline=(25, 75, 25),
        )

    # Start and finish markers.
    start_position = np.array([0.5, 0.12, float(game.maze.__len__() // 2) + 0.5])
    finish_position = np.array([
        float(len(game.maze[0])) - 0.5,
        0.12,
        float(len(game.maze) // 2) + 0.5,
    ])

    draw_world_marker(
        surface, start_position, 0.12, GREEN,
        eye, target, projection, depth_buffer,
    )
    draw_world_marker(
        surface, finish_position, 0.12, (235, 235, 235),
        eye, target, projection, depth_buffer,
    )


# =========================================================
# M11 - RENDER SIZE, 3D FIREWORK RAY, AND PARTICLE DRAWING
# =========================================================

def calculate_render_dimensions(window_width, window_height, quality_mode):
    """Return a framebuffer size that preserves the window aspect ratio."""
    if window_width <= 0 or window_height <= 0:
        raise ValueError("Window dimensions must be positive")
    if quality_mode not in QUALITY_PRESETS:
        raise ValueError(f"Unknown quality mode: {quality_mode}")

    preset_height = QUALITY_PRESETS[quality_mode]
    target_height = window_height if preset_height is None else preset_height
    target_height = min(1200, max(160, int(target_height)))
    target_width = max(1, int(round(window_width * target_height / window_height)))
    return target_width, target_height


def screen_to_world_ground(
    mouse_position,
    viewport,
    eye,
    target,
    projection,
    maze_columns,
    maze_rows,
):
    """Cast a screen click into the 3D scene and intersect ground Y=0.

    viewport is (left, top, displayed_width, displayed_height, scale),
    returned by present_frame(). A click outside the displayed 3D image,
    above the horizon, or outside the maze returns None.
    """
    if viewport is None:
        return None

    left, top, display_width, display_height, scale = viewport
    mouse_x, mouse_y = mouse_position

    if not (
        left <= mouse_x < left + display_width
        and top <= mouse_y < top + display_height
    ):
        return None

    render_x = (mouse_x - left) / scale
    render_y = (mouse_y - top) / scale

    right, up, forward = camera_basis(eye, target)
    camera_x = (render_x - RENDER_WIDTH * 0.5)
    camera_y = (render_y - RENDER_HEIGHT * 0.5)

    if projection == "perspective":
        ray_direction = normalize(
            forward
            + right * (camera_x / FOCAL_LENGTH)
            + up * (camera_y / FOCAL_LENGTH)
        )
        ray_origin = np.asarray(eye, dtype=float)
    else:
        ray_origin = (
            np.asarray(eye, dtype=float)
            + right * (camera_x / ORTHO_SCALE)
            + up * (camera_y / ORTHO_SCALE)
        )
        ray_direction = forward

    if abs(ray_direction[1]) < 1e-10:
        return None

    distance = -ray_origin[1] / ray_direction[1]
    if distance <= 0.0:
        return None

    world_position = ray_origin + ray_direction * distance

    if not (0.0 <= world_position[0] <= maze_columns):
        return None
    if not (0.0 <= world_position[2] <= maze_rows):
        return None

    world_position[1] = 0.12
    return world_position


def draw_particles_3d(
    surface,
    particle_system,
    eye,
    target,
    projection,
    depth_buffer,
):
    """Project 3D particles and depth-test them against opaque maze geometry."""
    for particle in particle_system.particles:
        world_radius = max(0.025, float(particle["size"]) / CELL)
        projected = project_world_position(
            particle["pos"],
            eye,
            target,
            projection,
            RENDER_WIDTH,
            RENDER_HEIGHT,
        )
        if projected is None:
            continue

        if not marker_is_visible(
            projected,
            projected[2],
            world_radius,
            depth_buffer,
        ):
            continue

        x, y, camera_depth = projected
        radius = projected_radius(world_radius, camera_depth, projection)
        fade = max(0.0, min(1.0, particle["life"] / particle["max_life"]))
        color = tuple(
            max(0, min(255, int(channel * fade)))
            for channel in particle["color"]
        )

        pygame.draw.circle(surface, color, (x, y), radius)
        if radius >= 3:
            highlight = tuple(min(255, int(channel * 1.15)) for channel in color)
            pygame.draw.circle(
                surface,
                highlight,
                (x - max(1, radius // 3), y - max(1, radius // 3)),
                max(1, radius // 3),
            )


# =========================================================
# WINDOW PRESENTATION AND HUD
# =========================================================

def present_frame(screen, scene_surface):
    """Scale the framebuffer into the window without changing its aspect ratio."""
    window_width, window_height = screen.get_size()
    scale = min(
        window_width / RENDER_WIDTH,
        window_height / RENDER_HEIGHT,
    )

    display_width = max(1, int(round(RENDER_WIDTH * scale)))
    display_height = max(1, int(round(RENDER_HEIGHT * scale)))

    display_surface = pygame.transform.smoothscale(
        scene_surface,
        (display_width, display_height),
    )

    screen.fill(BACKGROUND)
    left = (window_width - display_width) // 2
    top = (window_height - display_height) // 2
    screen.blit(display_surface, (left, top))

    return left, top, display_width, display_height, scale


def draw_hud(
    screen,
    font,
    small_font,
    game,
    projection,
    render_time_ms,
    player_position,
    status_message,
    quality_mode,
    triangle_count,
    fps,
):
    """Draw screen-space HUD after the 3D framebuffer, as required by the handbook."""
    window_width, window_height = screen.get_size()

    pygame.draw.rect(screen, (20, 45, 36), (0, 0, window_width, 112))
    pygame.draw.line(screen, (75, 135, 95), (0, 112), (window_width, 112), 2)

    elapsed_minutes = int(game.elapsed_time // 60)
    elapsed_seconds = int(game.elapsed_time % 60)

    header = (
        f"LEVEL: {game.level}     SCORE: {game.score}     "
        f"APPLES: {game.collected_apples}/4     "
        f"TIME: {elapsed_minutes:02d}:{elapsed_seconds:02d}"
    )
    screen.blit(font.render(header, True, WHITE), (14, 8))

    framebuffer_pixels = RENDER_WIDTH * RENDER_HEIGHT
    details = (
        f"{projection.upper()} | {quality_mode} | "
        f"Framebuffer: {RENDER_WIDTH}x{RENDER_HEIGHT} "
        f"({framebuffer_pixels:,} px) | "
        f"Triangles: {triangle_count} | Maze render: {render_time_ms:.1f} ms"
    )
    screen.blit(small_font.render(details, True, GREEN), (14, 42))

    position_text = (
        f"FPS: {fps:.1f} | Player: X={player_position[0]:.2f}, "
        f"Y={player_position[1]:.2f}, Z={player_position[2]:.2f} | "
        f"Birds: {len(game.birds)} | Water: {len(game.water_holes)}"
    )
    screen.blit(small_font.render(position_text, True, WHITE), (14, 65))

    if status_message:
        message_surface = small_font.render(status_message, True, GOLD)
        screen.blit(
            message_surface,
            (max(14, window_width - message_surface.get_width() - 18), 88),
        )

    controls = [
        "WASD: Move   SPACE: Jump   F: Firework at worm   LEFT CLICK: Firework on ground",
        "P: Projection   R: Restart   ARROWS: Camera   WHEEL: Zoom   C: Reset camera   ESC: Exit",
        "Quality: 1 FAST | 2 BALANCED | 3 HIGH | 4 NATIVE | F5: Cycle quality",
    ]
    for index, line in enumerate(controls):
        rendered = small_font.render(line, True, WHITE)
        screen.blit(
            rendered,
            (14, window_height - 64 + index * 18),
        )


# =========================================================
# MAIN GAME PREVIEW
# =========================================================

def main():
    global RENDER_WIDTH, RENDER_HEIGHT

    pygame.init()

    screen = pygame.display.set_mode(
        (WINDOW_WIDTH, WINDOW_HEIGHT),
        pygame.RESIZABLE,
    )
    pygame.display.set_caption("Worm's Garden Adventure 3D - M11 Particles, HUD and Quality")

    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 19, bold=True)
    small_font = pygame.font.SysFont("consolas", 13)

    # M8-M10 game state.
    game = GameSession(seed=42)
    player_position = create_player_position()
    jump_controller = JumpController()
    player_heading = np.array([1.0, 0.0, 0.0])

    # M11 particle state. This keeps the original 250-particle limit.
    particle_system = ParticleSystem3D(max_particles=250, seed=42)
    spark_timer = 0.0

    rows = len(game.maze)
    cols = len(game.maze[0])
    camera_target = np.array([cols / 2.0, 0.0, rows / 2.0], dtype=float)

    yaw = 0.0
    camera_height = CAMERA_HEIGHT
    camera_distance = CAMERA_DISTANCE
    projection = "perspective"
    quality_mode = DEFAULT_QUALITY

    def apply_quality_mode(mode):
        nonlocal scene_dirty
        global RENDER_WIDTH, RENDER_HEIGHT
        window_w, window_h = screen.get_size()
        RENDER_WIDTH, RENDER_HEIGHT = calculate_render_dimensions(
            window_w,
            window_h,
            mode,
        )
        scene_dirty = True

    RENDER_WIDTH, RENDER_HEIGHT = calculate_render_dimensions(
        *screen.get_size(),
        quality_mode,
    )

    running = True
    scene_dirty = True
    cached_scene = None
    cached_depth = None
    cached_eye = None
    cached_render_ms = 0.0
    cached_viewport = None

    # Approximate submitted-triangle count for this renderer:
    # 2 floor triangles plus 12 triangles per opaque wall box.
    triangle_count = 2 + 12 * len(game.wall_boxes)

    status_message = "Collect all 4 apples, then reach FINISH"
    status_remaining = 4.0
    quality_index = QUALITY_ORDER.index(quality_mode)

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.1)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.VIDEORESIZE:
                new_width = max(320, int(event.w))
                new_height = max(240, int(event.h))
                screen = pygame.display.set_mode(
                    (new_width, new_height),
                    pygame.RESIZABLE,
                )
                RENDER_WIDTH, RENDER_HEIGHT = calculate_render_dimensions(
                    new_width,
                    new_height,
                    quality_mode,
                )
                scene_dirty = True
                cached_viewport = None

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_SPACE:
                    jump_controller.start_jump()

                elif event.key == pygame.K_f:
                    # Handbook-approved 3D firework spawn rule:
                    # launch from the worm's current world position.
                    spawn = player_position.copy()
                    spawn[1] += 0.25
                    particle_system.create_firework(spawn)
                    status_message = "3D firework launched from worm position"
                    status_remaining = 2.0

                elif event.key == pygame.K_p:
                    projection = (
                        "orthographic"
                        if projection == "perspective"
                        else "perspective"
                    )
                    scene_dirty = True

                elif event.key == pygame.K_r:
                    game.restart()
                    player_position = create_player_position()
                    jump_controller.reset()
                    player_heading = np.array([1.0, 0.0, 0.0])
                    particle_system.clear()
                    spark_timer = 0.0
                    triangle_count = 2 + 12 * len(game.wall_boxes)
                    status_message = "Run restarted; old particles cleared"
                    status_remaining = 2.0
                    scene_dirty = True

                elif event.key == pygame.K_c:
                    yaw = 0.0
                    camera_height = CAMERA_HEIGHT
                    camera_distance = CAMERA_DISTANCE
                    scene_dirty = True

                elif event.key == pygame.K_LEFT:
                    yaw -= CAMERA_YAW_STEP
                    scene_dirty = True

                elif event.key == pygame.K_RIGHT:
                    yaw += CAMERA_YAW_STEP
                    scene_dirty = True

                elif event.key == pygame.K_UP:
                    camera_height = min(22.0, camera_height + CAMERA_HEIGHT_STEP)
                    scene_dirty = True

                elif event.key == pygame.K_DOWN:
                    camera_height = max(3.0, camera_height - CAMERA_HEIGHT_STEP)
                    scene_dirty = True

                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    quality_index = event.key - pygame.K_1
                    quality_mode = QUALITY_ORDER[quality_index]
                    apply_quality_mode(quality_mode)
                    status_message = f"Quality mode: {quality_mode}"
                    status_remaining = 2.0

                elif event.key == pygame.K_F5:
                    quality_index = (quality_index + 1) % len(QUALITY_ORDER)
                    quality_mode = QUALITY_ORDER[quality_index]
                    apply_quality_mode(quality_mode)
                    status_message = f"Quality mode: {quality_mode}"
                    status_remaining = 2.0

            elif event.type == pygame.MOUSEWHEEL:
                camera_distance = float(
                    np.clip(camera_distance - event.y * ZOOM_STEP, 8.0, 45.0)
                )
                scene_dirty = True

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                # Preserve the original click-to-firework interaction.
                # The click is cast into 3D and intersected with ground Y=0.
                if cached_eye is not None and cached_viewport is not None:
                    firework_position = screen_to_world_ground(
                        event.pos,
                        cached_viewport,
                        cached_eye,
                        camera_target,
                        projection,
                        cols,
                        rows,
                    )
                    if firework_position is not None:
                        particle_system.create_firework(firework_position)
                        status_message = "Firework launched at clicked ground position"
                        status_remaining = 2.0

        if not running:
            break

        # -------------------------------------------------
        # M8: HORIZONTAL MOVEMENT AND WALL COLLISION
        # -------------------------------------------------
        keys = pygame.key.get_pressed()
        direction = movement_direction(keys, pygame)

        moving = np.linalg.norm(direction) > 1e-8
        if moving:
            player_heading = direction.copy()

        player_position = move_player(
            player_position,
            direction,
            dt,
            game.wall_boxes,
        )

        # -------------------------------------------------
        # M9: REAL VERTICAL JUMP PHYSICS
        # -------------------------------------------------
        jump_controller.update(dt)
        player_position[1] = jump_controller.height

        # -------------------------------------------------
        # M10: BIRDS, HAZARDS, APPLES AND LEVEL RULES
        # -------------------------------------------------
        game.update(dt)
        collision = game.check_hazard_collisions(player_position)

        if collision is not None:
            player_position = create_player_position()
            jump_controller.reset()
            spark_timer = 0.0
            status_message = f"Hit by {collision}! Returned to START"
            status_remaining = 2.5

        else:
            newly_collected = game.collect_apples(player_position)
            if newly_collected:
                points = sum(apple.value for apple in newly_collected)
                status_message = f"Apple collected: +{points} points"
                status_remaining = 1.5

            finish_result = game.check_finish(player_position)
            if finish_result == "completed":
                player_position = create_player_position()
                jump_controller.reset()
                particle_system.clear()
                spark_timer = 0.0
                triangle_count = 2 + 12 * len(game.wall_boxes)
                status_message = f"Level completed! Now on level {game.level}"
                status_remaining = 3.0
                scene_dirty = True

            elif finish_result == "incomplete":
                player_position = create_player_position()
                jump_controller.reset()
                status_message = f"Collect the remaining {game.remaining_apples} apples first!"
                status_remaining = 2.5

        # -------------------------------------------------
        # M11: 3D SPARK TRAIL, PARTICLE PHYSICS AND CLEANUP
        # -------------------------------------------------
        if moving:
            spark_timer += dt
            while spark_timer >= SPARK_INTERVAL:
                trail_position = player_position.copy()
                horizontal_heading = np.array(
                    [player_heading[0], 0.0, player_heading[2]],
                    dtype=float,
                )
                heading_length = np.linalg.norm(horizontal_heading)
                if heading_length > 1e-8:
                    horizontal_heading /= heading_length
                    trail_position -= horizontal_heading * 0.22
                trail_position[1] += 0.08
                particle_system.create_spark(trail_position)
                spark_timer -= SPARK_INTERVAL
        else:
            spark_timer = 0.0

        particle_system.update(dt)

        if status_remaining > 0.0:
            status_remaining = max(0.0, status_remaining - dt)
        else:
            status_message = ""

        # -------------------------------------------------
        # CAMERA POSITION
        # -------------------------------------------------
        camera_eye = calculate_camera_position(
            camera_target,
            yaw,
            camera_distance,
            camera_height,
        )

        # -------------------------------------------------
        # RENDER STATIC MAZE ONLY WHEN CAMERA/LEVEL/SIZE CHANGES
        # -------------------------------------------------
        if scene_dirty or cached_scene is None:
            render_start = time.perf_counter()
            image, depth_buffer = render_maze(
                game.maze,
                width=RENDER_WIDTH,
                height=RENDER_HEIGHT,
                camera_position=camera_eye,
                target=camera_target,
                focal_length=FOCAL_LENGTH,
                projection=projection,
                ortho_scale=ORTHO_SCALE,
            )
            cached_render_ms = (time.perf_counter() - render_start) * 1000.0

            # Align the NumPy framebuffer and Z-buffer with Pygame's
            # top-left screen coordinate convention.
            image = np.flipud(image)
            cached_depth = np.flipud(depth_buffer) if depth_buffer is not None else None
            image = np.ascontiguousarray(image, dtype=np.uint8)
            cached_scene = pygame.image.frombuffer(
                image.tobytes(),
                (RENDER_WIDTH, RENDER_HEIGHT),
                "RGB",
            ).copy()
            cached_eye = camera_eye.copy()
            scene_dirty = False

        # Dynamic objects and particles render after opaque geometry.
        # Their projected centers are compared with the maze Z-buffer,
        # preventing sparks and fireworks from shining through walls.
        frame_surface = cached_scene.copy()
        draw_game_objects(
            frame_surface,
            game,
            player_position,
            player_heading,
            cached_eye,
            camera_target,
            projection,
            cached_depth,
        )
        draw_particles_3d(
            frame_surface,
            particle_system,
            cached_eye,
            camera_target,
            projection,
            cached_depth,
        )

        cached_viewport = present_frame(screen, frame_surface)
        draw_hud(
            screen,
            font,
            small_font,
            game,
            projection,
            cached_render_ms,
            player_position,
            status_message,
            quality_mode,
            triangle_count,
            clock.get_fps(),
        )
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
