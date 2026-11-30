"""Keep the garden camera cache separate from the most recently displayed view."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraSnapshot:
    """An immutable-by-convention copy of the camera used for one rendered view."""

    eye: np.ndarray
    target: np.ndarray
    projection: str
    ortho_scale: float | None = None

    @classmethod
    def create(cls, eye, target, projection, ortho_scale=None):
        if projection not in ("perspective", "orthographic"):
            raise ValueError("Projection must be 'perspective' or 'orthographic'.")
        eye_copy = np.asarray(eye, dtype=float).copy()
        target_copy = np.asarray(target, dtype=float).copy()
        if eye_copy.shape != (3,) or target_copy.shape != (3,):
            raise ValueError("Camera eye and target must be 3D vectors.")
        if not np.all(np.isfinite(eye_copy)) or not np.all(np.isfinite(target_copy)):
            raise ValueError("Camera eye and target must contain finite values.")
        if ortho_scale is not None and float(ortho_scale) <= 0.0:
            raise ValueError("Orthographic scale must be positive.")

        # The arrays are copied and marked read-only so a later camera update
        # cannot silently mutate a snapshot that belongs to an older frame.
        eye_copy.setflags(write=False)
        target_copy.setflags(write=False)
        return cls(
            eye=eye_copy,
            target=target_copy,
            projection=projection,
            ortho_scale=None if ortho_scale is None else float(ortho_scale),
        )


class CameraState:
    """Store the static garden camera and the camera for the visible frame.

    The follow camera updates only ``presented``. It must never overwrite
    ``garden``, because the garden framebuffer is cached from that camera.
    """

    def __init__(self):
        self.garden = None
        self.presented = None

    def cache_garden(self, eye, target, projection):
        """Remember the camera that produced the cached garden framebuffer."""
        self.garden = CameraSnapshot.create(eye, target, projection)

    def set_presented(self, eye, target, projection, ortho_scale=None):
        """Remember the camera that produced the frame currently on screen."""
        self.presented = CameraSnapshot.create(
            eye, target, projection, ortho_scale
        )
