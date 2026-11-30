import math
import time

import numpy as np
import pygame

from graphics.maze_renderer import render_maze
from graphics.scene_renderer import render_game_objects
from graphics.camera import camera_basis as shared_camera_basis
from graphics.render_quality import (
    QUALITY_ORDER, calculate_render_dimensions, projection_scales,
)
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

# Default software-renderer framebuffer. Higher quality presets increase
# the sampling resolution while projection scales preserve the same framing.
RENDER_WIDTH = 413
RENDER_HEIGHT = 300

# M11 quality modes. Heights are intentionally selectable because
# renderer cost grows with pixel count. FAST also offers a practical
# default for this CPU software renderer.
DEFAULT_QUALITY = "FAST"

NEAR_PLANE = 0.1

CAMERA_DISTANCE = 23.0
CAMERA_HEIGHT = 16.0
CAMERA_YAW_STEP = 0.12
CAMERA_HEIGHT_STEP = 1.0
ZOOM_STEP = 1.5

BACKGROUND = (42, 43, 69)
WHITE = (240, 240, 240)
GREEN = (100, 220, 130)
GOLD = (255, 190, 45)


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
    """Use the shared camera basis used by all 3D rendering code."""
    return shared_camera_basis(eye, target)


def active_projection_scales():
    return projection_scales(RENDER_HEIGHT)


def project_world_position(
    position,
    eye,
    target,
    projection,
    width,
    height,
):
    """Project a 3D point using the renderer's positive-Z camera convention."""
    right, up, forward = camera_basis(eye, target)
    relative = np.asarray(position, dtype=float) - np.asarray(eye, dtype=float)

    camera_x = float(np.dot(relative, right))
    camera_y = float(np.dot(relative, up))
    camera_z = float(np.dot(relative, forward))

    if camera_z <= NEAR_PLANE:
        return None

    focal_length, ortho_scale = projection_scales(height)
    if projection == "perspective":
        screen_x = width * 0.5 + focal_length * camera_x / camera_z
        screen_y = height * 0.5 - focal_length * camera_y / camera_z
    else:
        screen_x = width * 0.5 + ortho_scale * camera_x
        screen_y = height * 0.5 - ortho_scale * camera_y

    return int(round(screen_x)), int(round(screen_y)), camera_z


# =========================================================
# DEPTH-TESTED PARTICLE HELPERS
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
    focal_length, ortho_scale = active_projection_scales()
    if projection == "perspective":
        return max(2, int(focal_length * world_radius / max(camera_depth, NEAR_PLANE)))
    return max(2, int(ortho_scale * world_radius))


# =========================================================
# M11 - RENDER SIZE, 3D FIREWORK RAY, AND PARTICLE DRAWING
# =========================================================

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
    camera_x = render_x - RENDER_WIDTH * 0.5
    # Screen Y grows downward; camera-space Y grows upward.
    camera_y = RENDER_HEIGHT * 0.5 - render_y
    focal_length, ortho_scale = active_projection_scales()

    if projection == "perspective":
        ray_direction = normalize(
            forward
            + right * (camera_x / focal_length)
            + up * (camera_y / focal_length)
        )
        ray_origin = np.asarray(eye, dtype=float)
    else:
        ray_origin = (
            np.asarray(eye, dtype=float)
            + right * (camera_x / ortho_scale)
            + up * (camera_y / ortho_scale)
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
    pygame.draw.rect(
        screen,
        (196, 174, 151),
        pygame.Rect(left - 2, top - 2, display_width + 4, display_height + 4),
        width=2,
        border_radius=8,
    )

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
    """Draw a soft, storybook-style HUD over the 3D garden."""
    window_width, window_height = screen.get_size()
    cream = (250, 241, 220)
    mint = (176, 220, 184)
    gold = (255, 213, 135)
    muted = (196, 209, 199)
    panel_rect = pygame.Rect(14, 10, window_width - 28, 88)

    # Slightly translucent forest-glass panel with a pale green outline.
    panel = pygame.Surface((panel_rect.width, panel_rect.height), pygame.SRCALPHA)
    pygame.draw.rect(panel, (30, 53, 52, 232), panel.get_rect(), border_radius=18)
    screen.blit(panel, panel_rect.topleft)
    pygame.draw.rect(screen, (135, 184, 145), panel_rect, width=2, border_radius=18)

    title = font.render("WORM'S GARDEN ADVENTURE", True, cream)
    screen.blit(title, (panel_rect.x + 18, panel_rect.y + 10))

    elapsed_minutes = int(game.elapsed_time // 60)
    elapsed_seconds = int(game.elapsed_time % 60)
    stats = (
        f"LEVEL  {game.level:02d}     SCORE  {game.score:04d}     "
        f"APPLES  {game.collected_apples}/4     "
        f"TIME  {elapsed_minutes:02d}:{elapsed_seconds:02d}"
    )
    screen.blit(font.render(stats, True, gold), (panel_rect.x + 18, panel_rect.y + 43))

    diagnostics = (
        f"{projection.upper()}  |  {quality_mode}  |  "
        f"{RENDER_WIDTH}x{RENDER_HEIGHT}  |  {fps:.0f} FPS  |  "
        f"{render_time_ms:.0f} ms render  |  {triangle_count} maze triangles"
    )
    diagnostics_surface = small_font.render(diagnostics, True, muted)
    screen.blit(
        diagnostics_surface,
        (panel_rect.right - diagnostics_surface.get_width() - 18, panel_rect.y + 14),
    )

    if status_message:
        toast = small_font.render(status_message, True, (255, 226, 166))
        toast_x = max(panel_rect.x + 18, min(panel_rect.right - toast.get_width() - 18,
                                             window_width - toast.get_width() - 28))
        screen.blit(toast, (toast_x, panel_rect.y + 70))

    footer_rect = pygame.Rect(14, window_height - 89, window_width - 28, 75)
    footer = pygame.Surface((footer_rect.width, footer_rect.height), pygame.SRCALPHA)
    pygame.draw.rect(footer, (30, 53, 52, 224), footer.get_rect(), border_radius=15)
    screen.blit(footer, footer_rect.topleft)
    pygame.draw.rect(screen, (111, 157, 125), footer_rect, width=1, border_radius=15)

    controls_1 = "MOVE  WASD / ARROWS     JUMP  SPACE     ORBIT  Q / E     ZOOM  MOUSE WHEEL     HEIGHT  PAGE UP / DOWN"
    controls_2 = "COLLECT ALL 4 APPLES TO UNLOCK THE EXIT     F: FIREWORK     CLICK: GROUND FIREWORK     P: PROJECTION     R: RESTART"
    controls_3 = "C: RESET CAMERA     1-4 / F5: RENDER QUALITY     ESC: QUIT"
    screen.blit(small_font.render(controls_1, True, cream), (footer_rect.x + 15, footer_rect.y + 7))
    screen.blit(small_font.render(controls_2, True, mint), (footer_rect.x + 15, footer_rect.y + 29))
    screen.blit(small_font.render(controls_3, True, (225, 203, 169)), (footer_rect.x + 15, footer_rect.y + 51))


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
    pygame.display.set_caption("Worm's Garden Adventure 3D – The Enchanted Maze")

    clock = pygame.time.Clock()
    font = pygame.font.SysFont("segoeui", 18, bold=True)
    small_font = pygame.font.SysFont("segoeui", 12)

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
    cached_image = None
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

                elif event.key == pygame.K_q:
                    yaw -= CAMERA_YAW_STEP
                    scene_dirty = True

                elif event.key == pygame.K_e:
                    yaw += CAMERA_YAW_STEP
                    scene_dirty = True

                elif event.key == pygame.K_PAGEUP:
                    camera_height = min(22.0, camera_height + CAMERA_HEIGHT_STEP)
                    scene_dirty = True

                elif event.key == pygame.K_PAGEDOWN:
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
        direction = movement_direction(keys, pygame, camera_yaw=yaw)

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
        if scene_dirty or cached_image is None:
            render_start = time.perf_counter()
            focal_length, ortho_scale = active_projection_scales()
            cached_image, cached_depth = render_maze(
                game.maze,
                width=RENDER_WIDTH,
                height=RENDER_HEIGHT,
                camera_position=camera_eye,
                target=camera_target,
                focal_length=focal_length,
                projection=projection,
                ortho_scale=ortho_scale,
            )
            cached_render_ms = (time.perf_counter() - render_start) * 1000.0
            cached_image = np.ascontiguousarray(cached_image, dtype=np.uint8)
            cached_eye = camera_eye.copy()
            scene_dirty = False

        # Copy the cached opaque world and render live 3D meshes with the
        # same Z-buffer. Dynamic geometry therefore occludes correctly.
        frame_image = cached_image.copy()
        frame_depth = cached_depth.copy()
        focal_length, ortho_scale = active_projection_scales()
        render_game_objects(
            frame_image,
            frame_depth,
            game,
            player_position,
            player_heading,
            cached_eye,
            camera_target,
            focal_length,
            projection=projection,
            ortho_scale=ortho_scale,
        )
        frame_surface = pygame.image.frombuffer(
            np.ascontiguousarray(frame_image).tobytes(),
            (RENDER_WIDTH, RENDER_HEIGHT),
            "RGB",
        ).copy()
        draw_particles_3d(
            frame_surface,
            particle_system,
            cached_eye,
            camera_target,
            projection,
            frame_depth,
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
