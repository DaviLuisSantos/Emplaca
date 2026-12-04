"""Augmentations simulating gate-camera conditions.

Order matters and mirrors the physical process: surface (dirt, glare, shadow) -> geometry
(perspective, imprecise detector crop) -> sensor/scene (IR, exposure) -> optics (blur) ->
digitization (resolution, noise, compression).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class AugmentConfig:
    # Surface
    p_dirt: float = 0.35
    p_glare: float = 0.25
    p_shadow: float = 0.25
    # Geometry
    max_corner_jitter: float = 0.10  # fraction of plate size
    max_rotation_deg: float = 8.0
    margin: tuple[float, float] = (0.02, 0.15)  # crop padding around the plate, fraction of size
    # Scene / sensor
    p_ir: float = 0.30
    p_color_jitter: float = 0.8
    # Optics
    p_motion_blur: float = 0.30
    p_gaussian_blur: float = 0.30
    # Digitization
    p_downscale: float = 0.40
    p_noise: float = 0.50
    p_jpeg: float = 0.50


CLEAN = AugmentConfig(
    p_dirt=0, p_glare=0, p_shadow=0, max_corner_jitter=0, max_rotation_deg=0, margin=(0.05, 0.05),
    p_ir=0, p_color_jitter=0, p_motion_blur=0, p_gaussian_blur=0, p_downscale=0, p_noise=0, p_jpeg=0,
)


@dataclass(frozen=True)
class AugmentResult:
    image: np.ndarray  # RGB uint8
    ir: bool


def augment(plate: Image.Image, rng: np.random.Generator, cfg: AugmentConfig = AugmentConfig()) -> AugmentResult:
    rgba = np.asarray(plate.convert("RGBA")).astype(np.float32) / 255.0
    rgb, alpha = rgba[..., :3], rgba[..., 3:]
    # Decided up front because IR already saturates the plate: full-strength glare on top of it
    # erases the characters and would produce unreadable (mislabeled) samples.
    ir = rng.random() < cfg.p_ir

    if rng.random() < cfg.p_dirt:
        rgb = _dirt(rgb, rng)
    if rng.random() < cfg.p_shadow:
        rgb = _shadow(rgb, rng)
    if rng.random() < cfg.p_glare:
        rgb = _glare(rgb, rng, max_strength=0.4 if ir else 0.85)
    # numpy scalars (e.g. np.cos results) silently promote to float64, which cv2 rejects.
    rgb = rgb.astype(np.float32, copy=False)

    img, plate_mask = _warp_onto_background(rgb, alpha, rng, cfg)

    if ir:
        img = _infrared(img, plate_mask, rng)
    elif rng.random() < cfg.p_color_jitter:
        img = _color_jitter(img, rng)

    if rng.random() < cfg.p_motion_blur:
        img = _motion_blur(img, rng)
    if rng.random() < cfg.p_gaussian_blur:
        sigma = rng.uniform(0.5, 2.0)
        img = cv2.GaussianBlur(img, (0, 0), sigma)

    if rng.random() < cfg.p_downscale:
        img = _downscale(img, rng)
    if rng.random() < cfg.p_noise:
        # Monochrome (IR) sensors produce monochrome noise.
        noise_shape = (*img.shape[:2], 1) if ir else img.shape
        img = img + rng.normal(0, rng.uniform(0.01, 0.06), noise_shape).astype(np.float32)

    out = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if rng.random() < cfg.p_jpeg:
        out = _jpeg(out, int(rng.integers(15, 80)))
    return AugmentResult(out, ir)


def resize_to_height(img: np.ndarray, height: int, width: int | None = None) -> np.ndarray:
    """Resizes to ``height``; keeps aspect ratio unless ``width`` is given."""
    h, w = img.shape[:2]
    target_w = width or max(1, round(w * height / h))
    interp = cv2.INTER_AREA if height < h else cv2.INTER_CUBIC
    return cv2.resize(img, (target_w, height), interpolation=interp)


# --- Surface -----------------------------------------------------------------------------

def _dirt(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Brownish blotches multiplied onto the plate (mud, dust, rust)."""
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(2, 12))):
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.uniform(0.03, 0.25) * w), int(rng.uniform(0.03, 0.25) * h))
        cv2.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.3, 1.0)), -1)
    # Fine speckle on top of the blotches.
    speckle = (rng.random((h, w)) < rng.uniform(0.0, 0.03)).astype(np.float32)
    mask = np.maximum(mask, speckle)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.02 * w)) * rng.uniform(0.3, 0.8)
    tint = np.array([rng.uniform(0.35, 0.6), rng.uniform(0.28, 0.45), rng.uniform(0.15, 0.3)], np.float32)
    return rgb * (1 - mask[..., None]) + tint * rgb * mask[..., None]


def _shadow(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Half-plane shadow with a soft edge (gate arm, building, car body)."""
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    offset = rng.uniform(-0.3, 0.3) * max(h, w)
    dist = (xx - w / 2) * np.cos(angle) + (yy - h / 2) * np.sin(angle) - offset
    softness = rng.uniform(0.02, 0.15) * max(h, w)
    mask = (1 / (1 + np.exp(-dist / softness))).astype(np.float32)
    darkness = rng.uniform(0.3, 0.7)
    return rgb * (1 - darkness * mask[..., None])


def _glare(rgb: np.ndarray, rng: np.random.Generator, max_strength: float) -> np.ndarray:
    """Specular reflection: bright elliptical highlight that washes out the characters."""
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    sx, sy = rng.uniform(0.05, 0.4) * w, rng.uniform(0.1, 0.6) * h
    g = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    strength = rng.uniform(0.3, max_strength)
    return rgb + (1 - rgb) * (g * strength)[..., None]


# --- Geometry ----------------------------------------------------------------------------

def _warp_onto_background(
    rgb: np.ndarray, alpha: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the composited image and the warped plate mask (H, W, 1)."""
    h, w = rgb.shape[:2]
    margin_x = rng.uniform(*cfg.margin) * w
    margin_y = rng.uniform(*cfg.margin) * h * 2  # vertical crops are usually looser
    out_w, out_h = round(w + 2 * margin_x), round(h + 2 * margin_y)

    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-cfg.max_corner_jitter, cfg.max_corner_jitter, (4, 2)) * np.float32([w, h])
    dst = src + jitter.astype(np.float32)

    # Rotate around the plate center, then center the plate in the output canvas.
    theta = np.deg2rad(rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg))
    rot = np.float32([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    center = dst.mean(axis=0)
    dst = (dst - center) @ rot.T
    # Scale down if the transformed plate would not fit the canvas.
    span = dst.max(axis=0) - dst.min(axis=0)
    fit = min(1.0, (out_w - 2) / span[0], (out_h - 2) / span[1])
    dst = dst * fit + np.float32([out_w / 2, out_h / 2])

    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped_rgb = cv2.warpPerspective(rgb, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR)
    warped_alpha = cv2.warpPerspective(alpha, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR)[..., None]

    background = _background(out_h, out_w, rng)
    return warped_rgb * warped_alpha + background * (1 - warped_alpha), warped_alpha


def _background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Car body / bumper-like surroundings: solid paint, gradient, or textured noise."""
    base = rng.uniform(0, 1, 3).astype(np.float32)
    kind = rng.integers(0, 3)
    if kind == 0:
        bg = np.broadcast_to(base, (h, w, 3)).copy()
    elif kind == 1:
        other = rng.uniform(0, 1, 3).astype(np.float32)
        t = np.linspace(0, 1, h if rng.random() < 0.5 else w, dtype=np.float32)
        t = t[:, None, None] if t.shape[0] == h else t[None, :, None]
        bg = np.broadcast_to(base * (1 - t) + other * t, (h, w, 3)).copy()
    else:
        noise = rng.random((max(2, h // 8), max(2, w // 8), 1)).astype(np.float32)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
        bg = base * (0.6 + 0.4 * noise)
    # Occasional horizontal bumper lines.
    for _ in range(int(rng.integers(0, 3))):
        y = int(rng.integers(0, h))
        cv2.line(bg, (0, y), (w, y), tuple(float(v) for v in rng.uniform(0, 1, 3)), int(rng.integers(1, 4)))
    return np.clip(bg, 0, 1)


# --- Scene / sensor ----------------------------------------------------------------------

def _color_jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    contrast = rng.uniform(0.6, 1.3)
    brightness = rng.uniform(-0.25, 0.2)
    gains = rng.uniform(0.85, 1.15, 3).astype(np.float32)  # white balance
    gamma = rng.uniform(0.7, 1.5)
    img = (img - 0.5) * contrast + 0.5 + brightness
    img = np.clip(img * gains, 0, 1)
    return img ** gamma


def _infrared(img: np.ndarray, plate_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Night IR capture: monochrome; the retroreflective plate is blown out while the surroundings
    stay dark; colored inks (red/blue) read almost as dark as black; halo around bright areas."""
    # Saturated inks absorb near-IR much like black ink, so weight in the darkest channel
    # instead of using visible-light luminance (which would make gold/red text vanish).
    gray = 0.4 * cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) + 0.6 * img.min(axis=2)
    mask = plate_mask[..., 0]
    plate_gain = rng.uniform(1.2, 2.2)
    scene_gain = rng.uniform(0.05, 0.5)
    gray = gray * (scene_gain + (plate_gain - scene_gain) * mask) + rng.uniform(-0.05, 0.1)
    gray = np.clip(gray, 0, 1).astype(np.float32)
    if rng.random() < 0.6:
        bright = np.clip(gray - 0.8, 0, 1)
        halo = cv2.GaussianBlur(bright, (0, 0), rng.uniform(2, 8)) * rng.uniform(1.0, 3.0)
        gray = np.clip(gray + halo, 0, 1)
    gray = gray ** rng.uniform(0.8, 1.6)
    return np.repeat(gray[..., None], 3, axis=2)


# --- Optics / digitization ---------------------------------------------------------------

def _motion_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    length = int(rng.integers(3, max(4, img.shape[1] // 25)))
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    angle = rng.uniform(-30, 30)  # vehicles move mostly horizontally relative to the camera
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


def _downscale(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    target_h = int(rng.integers(18, 48))  # plates far from the camera are only a few pixels tall
    if target_h >= h:
        return img
    small = cv2.resize(img, (max(1, round(w * target_h / h)), target_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR if rng.random() < 0.5 else cv2.INTER_NEAREST)


def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return img
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
