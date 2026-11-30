"""Pure helpers for framebuffer sizing and resolution-aware projection."""

QUALITY_PRESETS = {
    "FAST": 300,
    "BALANCED": 420,
    "HIGH": 700,
    "NATIVE": None,
}
QUALITY_ORDER = ["FAST", "BALANCED", "HIGH", "NATIVE"]
BASE_RENDER_HEIGHT = 300
BASE_FOCAL_LENGTH = 420.0
BASE_ORTHO_SCALE = 13.0


def calculate_render_dimensions(window_width, window_height, quality_mode):
    """Return a quality-sized framebuffer while preserving aspect ratio."""
    if window_width <= 0 or window_height <= 0:
        raise ValueError("Window dimensions must be positive")
    if quality_mode not in QUALITY_PRESETS:
        raise ValueError(f"Unknown quality mode: {quality_mode}")

    preset_height = QUALITY_PRESETS[quality_mode]
    target_height = window_height if preset_height is None else preset_height
    target_height = min(1200, max(160, int(target_height)))
    target_width = max(1, int(round(window_width * target_height / window_height)))
    return target_width, target_height


def projection_scales(framebuffer_height):
    """Scale pixel-based projection constants to retain the same framing."""
    if framebuffer_height <= 0:
        raise ValueError("Framebuffer height must be positive")
    factor = float(framebuffer_height) / BASE_RENDER_HEIGHT
    return BASE_FOCAL_LENGTH * factor, BASE_ORTHO_SCALE * factor
