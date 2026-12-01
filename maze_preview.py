import math
import time

import numpy as np
import pygame

from graphics.maze_renderer import render_maze
from graphics.scene_renderer import render_game_objects
from graphics.camera import camera_basis as shared_camera_basis
from graphics.camera_state import CameraState
from graphics.follow_camera import (
    FOLLOW_PIXELS_PER_UNIT, FOLLOW_CAMERA_HEIGHT,
    build_follow_map, crop_follow_view,
)
from graphics.first_person import (
    FIRST_PERSON_LOOK_DOWN,
    first_person_camera_pose, first_person_focal_length,
    heading_from_yaw, heading_to_open_passage,
    next_view_mode, yaw_from_heading,
)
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


# Maximum frame rate; actual FPS depends on rendering load and display refresh.
TARGET_FPS = 120
FIRST_PERSON_HEIGHT_BY_QUALITY = {
    "FAST": 200,
    "BALANCED": 240,
    "HIGH": 280,
    "NATIVE": 320,
}
FIRST_PERSON_TURN_STEP = 0.12


# =========================================================
# DISPLAY AND RENDER SETTINGS
# =========================================================

WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 800

# Default software-renderer framebuffer. Higher quality presets increase
# the sampling resolution while projection scales preserve the same framing.
RENDER_WIDTH = 660
RENDER_HEIGHT = 480

# Quality modes trade CPU rendering cost for smoother edges and finer detail.
# BALANCED is the default; FAST is available for lower-powered systems.
DEFAULT_QUALITY = "BALANCED"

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
    ortho_scale_override=None,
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
    if ortho_scale_override is not None:
        ortho_scale = float(ortho_scale_override)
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

def marker_is_visible(
    screen_position, camera_depth, world_radius, depth_buffer,
    width=None, height=None,
):
    """Avoid drawing a marker when its center is hidden by a wall."""
    x, y, _ = screen_position
    width = RENDER_WIDTH if width is None else int(width)
    height = RENDER_HEIGHT if height is None else int(height)

    if not (0 <= x < width and 0 <= y < height):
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


def projected_radius(world_radius, camera_depth, projection, ortho_scale_override=None):
    focal_length, ortho_scale = active_projection_scales()
    if ortho_scale_override is not None:
        ortho_scale = float(ortho_scale_override)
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
    render_width=None,
    render_height=None,
    ortho_scale_override=None,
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
    render_width = RENDER_WIDTH if render_width is None else int(render_width)
    render_height = RENDER_HEIGHT if render_height is None else int(render_height)

    right, up, forward = camera_basis(eye, target)
    camera_x = render_x - render_width * 0.5
    # Screen Y grows downward; camera-space Y grows upward.
    camera_y = render_height * 0.5 - render_y
    focal_length, ortho_scale = projection_scales(render_height)
    if ortho_scale_override is not None:
        ortho_scale = float(ortho_scale_override)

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
    ortho_scale_override=None,
):
    """Project 3D particles and depth-test them against opaque maze geometry."""
    surface_width, surface_height = surface.get_size()
    for particle in particle_system.particles:
        world_radius = max(0.025, float(particle["size"]) / CELL)
        projected = project_world_position(
            particle["pos"],
            eye,
            target,
            projection,
            surface_width,
            surface_height,
            ortho_scale_override=ortho_scale_override,
        )
        if projected is None:
            continue

        if not marker_is_visible(
            projected,
            projected[2],
            world_radius,
            depth_buffer,
            width=surface_width,
            height=surface_height,
        ):
            continue

        x, y, camera_depth = projected
        radius = projected_radius(
            world_radius, camera_depth, projection,
            ortho_scale_override=ortho_scale_override,
        )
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
    source_width, source_height = scene_surface.get_size()
    scale = min(
        window_width / source_width,
        window_height / source_height,
    )

    display_width = max(1, int(round(source_width * scale)))
    display_height = max(1, int(round(source_height * scale)))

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
    camera_mode="GARDEN",
    render_width=None,
    render_height=None,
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

    shown_width = RENDER_WIDTH if render_width is None else int(render_width)
    shown_height = RENDER_HEIGHT if render_height is None else int(render_height)
    diagnostics = (
        f"{camera_mode} VIEW  |  {projection.upper()}  |  {quality_mode}  |  "
        f"{shown_width}x{shown_height}  |  {fps:.0f} FPS  |  "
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

    controls_1 = "MOVE  WASD / ARROWS     JUMP  SPACE     TELEPORT  T     CYCLE VIEWS  V"
    if camera_mode == "FOLLOW":
        controls_2 = "TOP-DOWN FOLLOW VIEW     PRESS V FOR WORM'S-EYE VIEW"
        controls_3 = "F: FIREWORK     CLICK: FIREWORK     R: RESTART     ESC: QUIT"
    elif camera_mode == "FIRST PERSON":
        controls_2 = "Q / E: TURN LEFT / RIGHT     MINIMAP: WORM, BIRDS, APPLES AND WATER"
        controls_3 = "V: GARDEN VIEW     F: FIREWORK     R: RESTART     1-4 / F5: QUALITY     ESC: QUIT"
    else:
        controls_2 = "ORBIT  Q / E     ZOOM  MOUSE WHEEL     HEIGHT  PAGE UP / DOWN     F: FIREWORK     CLICK: FIREWORK"
        controls_3 = "P: PROJECTION     C: RESET CAMERA     R: RESTART     1-4 / F5: QUALITY     ESC: QUIT"
    screen.blit(small_font.render(controls_1, True, cream), (footer_rect.x + 15, footer_rect.y + 7))
    screen.blit(small_font.render(controls_2, True, mint), (footer_rect.x + 15, footer_rect.y + 29))
    screen.blit(small_font.render(controls_3, True, (225, 203, 169)), (footer_rect.x + 15, footer_rect.y + 51))


# =========================================================
# FIRST-PERSON MINIMAP
# =========================================================

def draw_minimap(screen, game, player_position, small_font):
    """Draw a live maze map with the worm, birds, and remaining apples."""
    window_width, window_height = screen.get_size()
    rows = len(game.maze)
    cols = len(game.maze[0])

    panel_width = min(260, window_width - 28)
    panel_height = min(218, max(118, window_height - 132))
    panel_x = window_width - panel_width - 14
    panel_y = 108
    if panel_y + panel_height > window_height - 92:
        panel_y = max(104, window_height - panel_height - 92)

    panel_rect = pygame.Rect(panel_x, panel_y, panel_width, panel_height)
    panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
    pygame.draw.rect(panel, (26, 47, 45, 232), panel.get_rect(), border_radius=15)
    screen.blit(panel, panel_rect.topleft)
    pygame.draw.rect(screen, (145, 190, 151), panel_rect, width=2, border_radius=15)

    title = small_font.render("CURRENT MAZE", True, (249, 235, 205))
    screen.blit(title, (panel_x + 12, panel_y + 8))

    map_area = pygame.Rect(
        panel_x + 10,
        panel_y + 29,
        panel_width - 20,
        max(30, panel_height - 62),
    )
    cell_scale = min(map_area.width / cols, map_area.height / rows)
    map_width = max(cols, int(round(cols * cell_scale)))
    map_height = max(rows, int(round(rows * cell_scale)))
    map_x = map_area.x + (map_area.width - map_width) // 2
    map_y = map_area.y + (map_area.height - map_height) // 2
    cell_width = map_width / cols
    cell_height = map_height / rows

    map_rect = pygame.Rect(map_x, map_y, map_width, map_height)
    pygame.draw.rect(screen, (76, 105, 78), map_rect)

    # A subtle floor grid keeps individual passages legible at small sizes.
    for col in range(cols):
        for row in range(rows):
            left = map_x + int(round(col * cell_width))
            top = map_y + int(round(row * cell_height))
            right = map_x + int(round((col + 1) * cell_width))
            bottom = map_y + int(round((row + 1) * cell_height))
            if (col + row) % 2 == 0:
                pygame.draw.rect(
                    screen, (81, 112, 82),
                    pygame.Rect(left, top, max(1, right-left), max(1, bottom-top)),
                )

    wall_color = (226, 218, 191)
    wall_width = max(1, min(3, int(round(cell_scale * 0.20))))
    for row, maze_row in enumerate(game.maze):
        for col, cell in enumerate(maze_row):
            x0 = map_x + int(round(col * cell_width))
            x1 = map_x + int(round((col + 1) * cell_width))
            y0 = map_y + int(round(row * cell_height))
            y1 = map_y + int(round((row + 1) * cell_height))
            walls = cell["walls"]
            if walls["N"]:
                pygame.draw.line(screen, wall_color, (x0, y0), (x1, y0), wall_width)
            if walls["E"]:
                pygame.draw.line(screen, wall_color, (x1, y0), (x1, y1), wall_width)
            if walls["S"]:
                pygame.draw.line(screen, wall_color, (x0, y1), (x1, y1), wall_width)
            if walls["W"]:
                pygame.draw.line(screen, wall_color, (x0, y0), (x0, y1), wall_width)

    def map_point(position):
        px = map_x + int(round(float(position[0]) / cols * map_width))
        py = map_y + int(round(float(position[2]) / rows * map_height))
        return (
            max(map_x + 1, min(map_x + map_width - 1, px)),
            max(map_y + 1, min(map_y + map_height - 1, py)),
        )

    # Finish marker, then water hazards, uncollected apples, and moving enemies.
    finish_point = map_point((cols - 0.5, 0.0, rows // 2 + 0.5))
    pygame.draw.circle(screen, (238, 239, 222), finish_point, max(2, wall_width + 1))

    # Blue/cyan dots show the exact ground-hazard cells so players can plan
    # their route and line up jumps before reaching a puddle.
    water_radius = max(3, int(round(cell_scale * 0.32)))
    for hole in game.water_holes:
        water_point = map_point(hole.position)
        pygame.draw.circle(screen, (20, 72, 91), water_point, water_radius + 1)
        pygame.draw.circle(screen, (72, 218, 230), water_point, water_radius)
        pygame.draw.circle(screen, (190, 250, 245), water_point, max(1, water_radius // 3))

    apple_radius = max(2, int(round(cell_scale * 0.26)))
    for apple in game.apples:
        if not apple.collected:
            pygame.draw.circle(
                screen, (255, 207, 63), map_point(apple.position_at(game.elapsed_time)),
                apple_radius,
            )

    bird_radius = max(2, int(round(cell_scale * 0.25)))
    for bird in game.birds:
        pygame.draw.circle(screen, (235, 73, 82), map_point(bird.position), bird_radius)

    player_point = map_point(player_position)
    pygame.draw.circle(screen, (22, 49, 49), player_point, max(4, int(round(cell_scale * 0.43))))
    pygame.draw.circle(screen, (94, 255, 203), player_point, max(3, int(round(cell_scale * 0.32))))
    pygame.draw.circle(screen, (246, 255, 232), player_point, max(1, int(round(cell_scale * 0.12))))

    # Compact four-item legend beneath the map.
    legend_y = panel_y + panel_height - 19
    legend_items = (
        ((94, 255, 203), "WORM"),
        ((235, 73, 82), "BIRDS"),
        ((255, 207, 63), "APPLES"),
        ((72, 218, 230), "WATER"),
    )
    legend_start = panel_x + 12
    legend_step = (panel_width - 24) // len(legend_items)
    for index, (color, label) in enumerate(legend_items):
        legend_x = legend_start + index * legend_step
        pygame.draw.circle(screen, color, (legend_x + 3, legend_y + 5), 3)
        legend_surface = small_font.render(label, True, (229, 229, 207))
        screen.blit(legend_surface, (legend_x + 10, legend_y))

    return panel_rect


# =========================================================
# LEVEL-COMPLETE SCREEN
# =========================================================

def next_level_button_rect(window_size):
    """Return the clickable Next Level button rectangle for this window."""
    window_width, window_height = window_size
    panel_height = min(390, window_height - 32)
    panel_top = (window_height - panel_height) // 2
    button_width = min(300, max(180, window_width - 72))
    button_height = 58
    return pygame.Rect(
        (window_width - button_width) // 2,
        panel_top + panel_height - 80,
        button_width,
        button_height,
    )


def draw_level_complete_overlay(screen, level_number, score, title_font, body_font, button_font):
    """Draw a celebratory pause screen and return its Next Level button."""
    window_width, window_height = screen.get_size()
    shade = pygame.Surface((window_width, window_height), pygame.SRCALPHA)
    shade.fill((9, 20, 25, 190))
    screen.blit(shade, (0, 0))

    panel_width = min(620, window_width - 32)
    panel_height = min(390, window_height - 32)
    panel_rect = pygame.Rect(
        (window_width - panel_width) // 2,
        (window_height - panel_height) // 2,
        panel_width,
        panel_height,
    )
    panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
    pygame.draw.rect(panel, (29, 57, 55, 246), panel.get_rect(), border_radius=26)
    screen.blit(panel, panel_rect.topleft)
    pygame.draw.rect(screen, (208, 190, 133), panel_rect, width=3, border_radius=26)

    title = title_font.render("LEVEL COMPLETE!", True, (255, 225, 148))
    title_rect = title.get_rect(
        center=(window_width // 2, panel_rect.y + int(panel_height * 0.21))
    )
    screen.blit(title, title_rect)

    subtitle = body_font.render(
        f"Wonderful work! You finished Level {level_number}.",
        True,
        (245, 244, 224),
    )
    subtitle_rect = subtitle.get_rect(
        center=(window_width // 2, panel_rect.y + int(panel_height * 0.39))
    )
    screen.blit(subtitle, subtitle_rect)

    score_line = body_font.render(
        f"Your adventure score: {score}",
        True,
        (190, 230, 190),
    )
    score_rect = score_line.get_rect(
        center=(window_width // 2, panel_rect.y + int(panel_height * 0.52))
    )
    screen.blit(score_line, score_rect)

    # Small decorative stars belong to the 2D interface, not the 3D world.
    if panel_height >= 280:
        star_y = panel_rect.y + int(panel_height * 0.65)
        for offset in (-76, 0, 76):
            center = (window_width // 2 + offset, star_y)
            pygame.draw.circle(screen, (255, 218, 112), center, 5)
            pygame.draw.circle(screen, (255, 245, 201), center, 2)

    button_rect = next_level_button_rect((window_width, window_height))
    mouse_over = button_rect.collidepoint(pygame.mouse.get_pos())
    button_color = (116, 174, 123) if mouse_over else (83, 145, 105)
    pygame.draw.rect(screen, button_color, button_rect, border_radius=17)
    pygame.draw.rect(screen, (230, 220, 174), button_rect, width=2, border_radius=17)
    button_text = button_font.render("NEXT LEVEL  →", True, (255, 250, 231))
    screen.blit(button_text, button_text.get_rect(center=button_rect.center))
    return button_rect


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
    complete_title_font = pygame.font.SysFont("segoeui", 38, bold=True)
    complete_body_font = pygame.font.SysFont("segoeui", 21)
    complete_button_font = pygame.font.SysFont("segoeui", 19, bold=True)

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
    garden_target = np.array([cols / 2.0, 0.0, rows / 2.0], dtype=float)
    camera_state = CameraState()

    yaw = 0.0
    camera_height = CAMERA_HEIGHT
    camera_distance = CAMERA_DISTANCE
    projection = "perspective"
    quality_mode = DEFAULT_QUALITY
    view_mode = "GARDEN"
    top_down_mode = False
    first_person_mode = False
    first_person_yaw = yaw_from_heading(player_heading)
    follow_map_image = None
    follow_map_depth = None
    follow_map_target = None
    finish_warning_active = False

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
    cached_render_ms = 0.0
    cached_viewport = None
    minimap_rect = None
    cached_frame_width = RENDER_WIDTH
    cached_frame_height = RENDER_HEIGHT
    frozen_background = None

    # Approximate submitted-triangle count for this renderer:
    # 2 floor triangles plus 12 triangles per opaque wall box.
    triangle_count = 2 + 12 * len(game.wall_boxes)

    status_message = "Collect all 4 apples, then reach FINISH"
    status_remaining = 4.0
    quality_index = QUALITY_ORDER.index(quality_mode)

    def start_next_level():
        nonlocal player_position, player_heading, first_person_yaw, spark_timer
        nonlocal triangle_count, follow_map_image, follow_map_depth
        nonlocal follow_map_target, finish_warning_active, status_message
        nonlocal status_remaining, scene_dirty, cached_image, cached_depth
        nonlocal cached_render_ms, cached_viewport, cached_frame_width
        nonlocal cached_frame_height, frozen_background

        if not game.advance_to_next_level():
            return

        player_position = create_player_position()
        player_heading = np.array([1.0, 0.0, 0.0])
        if first_person_mode:
            player_heading = heading_to_open_passage(
                game.maze, player_position, player_heading
            )
        first_person_yaw = yaw_from_heading(player_heading)
        jump_controller.reset()
        particle_system.clear()
        spark_timer = 0.0
        triangle_count = 2 + 12 * len(game.wall_boxes)
        follow_map_image = None
        follow_map_depth = None
        follow_map_target = None
        finish_warning_active = False
        cached_image = None
        cached_depth = None
        cached_render_ms = 0.0
        cached_viewport = None
        cached_frame_width = RENDER_WIDTH
        cached_frame_height = RENDER_HEIGHT
        frozen_background = None
        scene_dirty = True
        status_message = f"Level {game.level} begins — collect all 4 apples!"
        status_remaining = 3.0

    while running:
        dt = min(clock.tick(TARGET_FPS) / 1000.0, 0.1)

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
                frozen_background = None

            elif game.level_completed:
                # While the level-end screen is visible, gameplay inputs are
                # paused. Enter/Space or the on-screen button continues.
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                        start_next_level()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    button_rect = next_level_button_rect(screen.get_size())
                    if button_rect.collidepoint(event.pos):
                        start_next_level()

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_SPACE:
                    jump_controller.start_jump()

                elif event.key == pygame.K_t:
                    try:
                        player_position = game.random_safe_teleport_position(
                            player_position
                        )
                        if first_person_mode:
                            player_heading = heading_to_open_passage(
                                game.maze, player_position, player_heading
                            )
                            first_person_yaw = yaw_from_heading(player_heading)
                        jump_controller.reset()
                        spark_timer = 0.0
                        finish_warning_active = False
                        status_message = "✨ Teleported to a random safe part of the maze!"
                        status_remaining = 2.5
                    except RuntimeError as error:
                        status_message = str(error)
                        status_remaining = 2.5

                elif event.key == pygame.K_v:
                    view_mode = next_view_mode(view_mode)
                    top_down_mode = view_mode == "FOLLOW"
                    first_person_mode = view_mode == "FIRST_PERSON"
                    cached_viewport = None
                    if first_person_mode:
                        player_heading = heading_to_open_passage(
                            game.maze, player_position, player_heading
                        )
                        first_person_yaw = yaw_from_heading(player_heading)
                        status_message = "Worm's-eye view — Q/E turn, V returns to the garden"
                    elif top_down_mode:
                        status_message = "Top-down follow view — press V for worm's-eye view"
                    else:
                        status_message = "Original garden camera restored"
                    status_remaining = 2.5

                elif event.key == pygame.K_f:
                    # Handbook-approved 3D firework spawn rule:
                    # launch from the worm's current world position.
                    spawn = player_position.copy()
                    spawn[1] += 0.25
                    particle_system.create_firework(spawn)
                    status_message = "3D firework launched from worm position"
                    status_remaining = 2.0

                elif event.key == pygame.K_p and not top_down_mode and not first_person_mode:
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
                    if first_person_mode:
                        player_heading = heading_to_open_passage(
                            game.maze, player_position, player_heading
                        )
                    first_person_yaw = yaw_from_heading(player_heading)
                    particle_system.clear()
                    spark_timer = 0.0
                    triangle_count = 2 + 12 * len(game.wall_boxes)
                    follow_map_image = None
                    follow_map_depth = None
                    follow_map_target = None
                    finish_warning_active = False
                    status_message = "Run restarted; old particles cleared"
                    status_remaining = 2.0
                    scene_dirty = True

                elif event.key == pygame.K_c:
                    if first_person_mode:
                        player_heading = heading_to_open_passage(
                            game.maze, player_position, [1.0, 0.0, 0.0]
                        )
                        first_person_yaw = yaw_from_heading(player_heading)
                    elif not top_down_mode:
                        yaw = 0.0
                        camera_height = CAMERA_HEIGHT
                        camera_distance = CAMERA_DISTANCE
                        scene_dirty = True

                elif event.key == pygame.K_q and not top_down_mode:
                    if first_person_mode:
                        first_person_yaw -= FIRST_PERSON_TURN_STEP
                        player_heading = heading_from_yaw(first_person_yaw)
                    else:
                        yaw -= CAMERA_YAW_STEP
                        scene_dirty = True

                elif event.key == pygame.K_e and not top_down_mode:
                    if first_person_mode:
                        first_person_yaw += FIRST_PERSON_TURN_STEP
                        player_heading = heading_from_yaw(first_person_yaw)
                    else:
                        yaw += CAMERA_YAW_STEP
                        scene_dirty = True

                elif event.key == pygame.K_PAGEUP and not top_down_mode and not first_person_mode:
                    camera_height = min(22.0, camera_height + CAMERA_HEIGHT_STEP)
                    scene_dirty = True

                elif event.key == pygame.K_PAGEDOWN and not top_down_mode and not first_person_mode:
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

            elif event.type == pygame.MOUSEWHEEL and not top_down_mode and not first_person_mode:
                camera_distance = float(
                    np.clip(camera_distance - event.y * ZOOM_STEP, 8.0, 45.0)
                )
                scene_dirty = True

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if (
                    first_person_mode
                    and minimap_rect is not None
                    and minimap_rect.collidepoint(event.pos)
                ):
                    continue
                # Preserve the original click-to-firework interaction.
                # The click is cast into 3D and intersected with ground Y=0.
                # Use the camera snapshot belonging to the frame currently
                # visible on screen.  This remains correct even if V was
                # pressed earlier in the same event batch.
                presented_camera = camera_state.presented
                if presented_camera is not None and cached_viewport is not None:
                    firework_position = screen_to_world_ground(
                        event.pos,
                        cached_viewport,
                        presented_camera.eye,
                        presented_camera.target,
                        presented_camera.projection,
                        cols,
                        rows,
                        render_width=cached_frame_width,
                        render_height=cached_frame_height,
                        ortho_scale_override=presented_camera.ortho_scale,
                    )
                    if firework_position is not None:
                        particle_system.create_firework(firework_position)
                        status_message = "Firework launched at clicked ground position"
                        status_remaining = 2.0

        if not running:
            break

        if game.level_completed and frozen_background is not None:
            screen.blit(frozen_background, (0, 0))
            draw_level_complete_overlay(
                screen,
                game.completed_level_number,
                game.score,
                complete_title_font,
                complete_body_font,
                complete_button_font,
            )
            pygame.display.flip()
            continue

        # -------------------------------------------------
        # M8: HORIZONTAL MOVEMENT AND WALL COLLISION
        # -------------------------------------------------
        keys = pygame.key.get_pressed()
        if top_down_mode:
            movement_yaw = 0.0
        elif first_person_mode:
            movement_yaw = first_person_yaw
        else:
            movement_yaw = yaw
        direction = (
            np.zeros(3, dtype=float)
            if game.level_completed
            else movement_direction(keys, pygame, camera_yaw=movement_yaw)
        )

        moving = np.linalg.norm(direction) > 1e-8
        # In first-person, the camera heading is independent from strafing or
        # walking backwards. Q/E explicitly turns both the camera and worm.
        if moving and not first_person_mode:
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
        jump_controller.update(0.0 if game.level_completed else dt)
        player_position[1] = jump_controller.height

        # -------------------------------------------------
        # M10: BIRDS, HAZARDS, APPLES AND LEVEL RULES
        # -------------------------------------------------
        if not game.level_completed:
            game.update(dt)
        collision = (
            None
            if game.level_completed
            else game.check_hazard_collisions(player_position)
        )

        if collision is not None:
            player_position = create_player_position()
            if first_person_mode:
                player_heading = heading_to_open_passage(
                    game.maze, player_position, player_heading
                )
                first_person_yaw = yaw_from_heading(player_heading)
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

            finish_result = (
                None
                if game.level_completed
                else game.check_finish(player_position)
            )
            if finish_result == "completed":
                finish_warning_active = False
                status_message = "Level completed! Choose NEXT LEVEL to continue."
                status_remaining = 0.0

            elif finish_result == "incomplete":
                # The finish marker is not a trap: touching it early leaves
                # the worm exactly where it is.  Show the reminder only once
                # until the worm leaves the finish area.
                if not finish_warning_active:
                    status_message = (
                        f"Collect the remaining {game.remaining_apples} apples "
                        "to unlock the finish!"
                    )
                    status_remaining = 2.5
                finish_warning_active = True
            else:
                finish_warning_active = False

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

        particle_system.update(0.0 if game.level_completed else dt)

        if status_remaining > 0.0 and not game.level_completed:
            status_remaining = max(0.0, status_remaining - dt)
        else:
            status_message = ""

        # -------------------------------------------------
        # CAMERA POSITION AND FRAME RENDERING
        # -------------------------------------------------
        if top_down_mode:
            # Render the whole overhead garden only when entering the mode
            # or when the maze changes.  Each frame then scrolls a viewport
            # around the player instead of re-rasterizing the static world.
            if follow_map_image is None or follow_map_depth is None:
                render_start = time.perf_counter()
                (
                    follow_map_image,
                    follow_map_depth,
                    follow_map_target,
                ) = build_follow_map(game.maze, FOLLOW_PIXELS_PER_UNIT)
                cached_render_ms = (time.perf_counter() - render_start) * 1000.0

            view_width = min(RENDER_WIDTH, follow_map_image.shape[1])
            view_height = min(RENDER_HEIGHT, follow_map_image.shape[0])
            (
                view_image,
                view_depth,
                active_target,
                _crop_origin,
            ) = crop_follow_view(
                follow_map_image,
                follow_map_depth,
                follow_map_target,
                player_position,
                view_width,
                view_height,
                FOLLOW_PIXELS_PER_UNIT,
            )
            active_eye = active_target + np.array(
                [0.0, FOLLOW_CAMERA_HEIGHT, 0.0], dtype=float
            )
            frame_image = view_image.copy()
            frame_depth = view_depth.copy()
            render_game_objects(
                frame_image,
                frame_depth,
                game,
                player_position,
                player_heading,
                active_eye,
                active_target,
                FOLLOW_PIXELS_PER_UNIT,
                projection="orthographic",
                ortho_scale=FOLLOW_PIXELS_PER_UNIT,
            )
            frame_surface = pygame.image.frombuffer(
                np.ascontiguousarray(frame_image).tobytes(),
                (view_width, view_height),
                "RGB",
            ).copy()
            draw_particles_3d(
                frame_surface,
                particle_system,
                active_eye,
                active_target,
                "orthographic",
                frame_depth,
                ortho_scale_override=FOLLOW_PIXELS_PER_UNIT,
            )
            active_ortho_scale = FOLLOW_PIXELS_PER_UNIT
            cached_frame_width = view_width
            cached_frame_height = view_height
            active_projection = "orthographic"
            active_triangle_count = 2 + 12 * len(game.wall_boxes)
        elif first_person_mode:
            # The first-person camera must move with the worm, so the maze is
            # rasterized each frame. Cap its internal height to keep the
            # software renderer responsive; all visible world objects remain
            # genuine depth-tested 3D meshes.
            first_height = min(
                RENDER_HEIGHT, FIRST_PERSON_HEIGHT_BY_QUALITY[quality_mode]
            )
            first_width = max(
                1, int(round(first_height * RENDER_WIDTH / RENDER_HEIGHT))
            )
            focal_length = first_person_focal_length(first_height)
            _, ortho_scale = projection_scales(first_height)
            active_eye, active_target = first_person_camera_pose(
                player_position,
                player_heading,
                look_down=FIRST_PERSON_LOOK_DOWN,
            )
            render_start = time.perf_counter()
            frame_image, frame_depth = render_maze(
                game.maze,
                width=first_width,
                height=first_height,
                camera_position=active_eye,
                target=active_target,
                focal_length=focal_length,
                projection="perspective",
                ortho_scale=ortho_scale,
                include_landscape=False,
                include_clouds=False,
                wall_boxes=game.wall_boxes,
                frustum_cull=True,
                max_view_distance=5.0,
                fast_mode=True,
            )
            render_game_objects(
                frame_image,
                frame_depth,
                game,
                player_position,
                player_heading,
                active_eye,
                active_target,
                focal_length,
                projection="perspective",
                ortho_scale=ortho_scale,
                draw_player=False,
                cull_objects=True,
                max_object_distance=5.0,
            )
            frame_surface = pygame.image.frombuffer(
                np.ascontiguousarray(frame_image).tobytes(),
                (first_width, first_height),
                "RGB",
            ).copy()
            draw_particles_3d(
                frame_surface,
                particle_system,
                active_eye,
                active_target,
                "perspective",
                frame_depth,
            )
            cached_render_ms = (time.perf_counter() - render_start) * 1000.0
            cached_frame_width = first_width
            cached_frame_height = first_height
            active_projection = "perspective"
            active_ortho_scale = None
            active_triangle_count = 2 + 12 * len(game.wall_boxes)
        else:
            camera_eye = calculate_camera_position(
                garden_target,
                yaw,
                camera_distance,
                camera_height,
            )

            # Render static maze only when camera/level/size changes.
            if scene_dirty or cached_image is None:
                render_start = time.perf_counter()
                focal_length, ortho_scale = active_projection_scales()
                cached_image, cached_depth = render_maze(
                    game.maze,
                    width=RENDER_WIDTH,
                    height=RENDER_HEIGHT,
                    camera_position=camera_eye,
                    target=garden_target,
                    focal_length=focal_length,
                    projection=projection,
                    ortho_scale=ortho_scale,
                )
                cached_render_ms = (time.perf_counter() - render_start) * 1000.0
                cached_image = np.ascontiguousarray(cached_image, dtype=np.uint8)
                camera_state.cache_garden(
                    camera_eye, garden_target, projection
                )
                scene_dirty = False

            garden_camera = camera_state.garden
            if garden_camera is None:
                raise RuntimeError("Garden camera was not initialized with its framebuffer.")

            frame_image = cached_image.copy()
            frame_depth = cached_depth.copy()
            focal_length, ortho_scale = active_projection_scales()
            render_game_objects(
                frame_image,
                frame_depth,
                game,
                player_position,
                player_heading,
                garden_camera.eye,
                garden_camera.target,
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
                garden_camera.eye,
                garden_camera.target,
                projection,
                frame_depth,
            )
            cached_frame_width = RENDER_WIDTH
            cached_frame_height = RENDER_HEIGHT
            active_projection = projection
            active_ortho_scale = None
            active_eye = garden_camera.eye
            active_target = garden_camera.target
            active_triangle_count = triangle_count

        # Save the camera pose for input that refers to the frame just drawn.
        # In particular, do not let the follow camera replace the garden cache.
        camera_state.set_presented(
            active_eye, active_target, active_projection, active_ortho_scale
        )
        cached_viewport = present_frame(screen, frame_surface)
        draw_hud(
            screen,
            font,
            small_font,
            game,
            active_projection,
            cached_render_ms,
            player_position,
            status_message,
            quality_mode,
            active_triangle_count,
            clock.get_fps(),
            camera_mode=(
                "FOLLOW" if top_down_mode
                else "FIRST PERSON" if first_person_mode
                else "GARDEN"
            ),
            render_width=cached_frame_width,
            render_height=cached_frame_height,
        )
        if first_person_mode and not game.level_completed:
            minimap_rect = draw_minimap(screen, game, player_position, small_font)
        else:
            minimap_rect = None
        if game.level_completed:
            if frozen_background is None:
                frozen_background = screen.copy()
            draw_level_complete_overlay(
                screen,
                game.completed_level_number,
                game.score,
                complete_title_font,
                complete_body_font,
                complete_button_font,
            )
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
