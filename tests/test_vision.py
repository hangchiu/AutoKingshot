"""Unit tests for VisionEngine (608x1080 matching, scaling, color, and cooldown detection)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.models import ROI, VisionConfig
from core.vision import VisionEngine


def _make_distinct_icon(size: tuple[int, int] = (48, 48), color: tuple[int, int, int] = (30, 180, 240)) -> np.ndarray:
    """Create a synthetic high-contrast textured icon so template matching is unambiguous."""
    h, w = size
    icon = np.full((h, w, 3), color, dtype=np.uint8)
    cv2.rectangle(icon, (4, 4), (w - 5, h - 5), (255, 255, 255), 2)
    cv2.line(icon, (6, 6), (w - 7, h - 7), (20, 40, 200), 3)
    cv2.circle(icon, (w // 2, h // 2), min(w, h) // 4, (50, 230, 80), -1)
    return icon


def _save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    path.write_bytes(buf.tobytes())


def test_template_match_at_reference_and_scaled_resolution(tmp_path: Path) -> None:
    icon = _make_distinct_icon((48, 48))
    _save_png(tmp_path / "test_icon.png", icon)

    frame_608 = np.full((1080, 608, 3), 25, dtype=np.uint8)
    frame_608[120:168, 520:568] = icon

    vision = VisionEngine(
        assets_dir=tmp_path,
        config=VisionConfig(enable_ocr=False),
        reference_size=(608, 1080),
    )

    # Exact 608x1080 match
    m = vision.find_template(frame_608, "test_icon.png", roi=ROI(0.8, 0.05, 1.0, 0.25))
    assert m is not None
    assert m.x == 520 and m.y == 120
    assert m.confidence > 0.98

    # Resized window (e.g. 540x960) should still match via automatic ratio scaling
    frame_scaled = cv2.resize(frame_608, (540, 960), interpolation=cv2.INTER_AREA)
    m_scaled = vision.find_template(
        frame_scaled, "test_icon.png", roi=ROI(0.8, 0.05, 1.0, 0.25), threshold=0.75
    )
    assert m_scaled is not None
    assert abs(m_scaled.center[0] / 540 - m.center[0] / 608) < 0.02


def test_color_check_rejects_grayed_out_icon(tmp_path: Path) -> None:
    icon = _make_distinct_icon((48, 48), color=(30, 180, 240))
    _save_png(tmp_path / "active_btn.png", icon)

    # Grayscale version of the exact same icon (simulating cooldown disabled button)
    gray_1ch = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray_1ch, cv2.COLOR_GRAY2BGR)

    frame = np.full((1080, 608, 3), 20, dtype=np.uint8)
    frame[500:548, 250:298] = gray_bgr

    vision = VisionEngine(assets_dir=tmp_path, config=VisionConfig(enable_ocr=False))

    # Without color check, grayscale match succeeds
    assert vision.find_template(frame, "active_btn.png", check_color=False) is not None
    # With color check, grayed-out button is rejected
    assert vision.find_template(frame, "active_btn.png", check_color=True) is None


def test_cooldown_detection_by_saturation_and_ocr_timer(tmp_path: Path) -> None:
    frame = np.full((1080, 608, 3), 30, dtype=np.uint8)
    # Bright colored active decree card
    frame[300:380, 60:220] = (40, 190, 240)
    # Grayed-out cooldown decree card
    frame[420:500, 60:220] = (115, 115, 115)

    vision = VisionEngine(assets_dir=tmp_path, config=VisionConfig(enable_ocr=False))

    cd_active, _ = vision.detect_cooldown_in_box(frame, (60, 300, 220, 380))
    assert cd_active is False

    cd_gray, reason = vision.detect_cooldown_in_box(frame, (60, 420, 220, 500))
    assert cd_gray is True
    assert "飽和度" in reason

    # OCR timer patterns
    assert VisionEngine.is_cooldown_text("05:23:10") is True
    assert VisionEngine.is_cooldown_text("冷卻中 12時30分") is True
    assert VisionEngine.is_cooldown_text("冷卻中") is True
    assert VisionEngine.is_cooldown_text("立即生產") is False
    # Static rule descriptions must NOT be misclassified as active cooldown
    assert VisionEngine.is_cooldown_text("冷卻時間：24小時") is False
    assert VisionEngine.is_cooldown_text("冷卻時間 1天") is False
    assert VisionEngine.is_cooldown_text("技能冷卻時間") is False


def test_ocr_output_supports_v2_and_legacy_formats(tmp_path: Path) -> None:
    frame = np.full((1080, 608, 3), 20, dtype=np.uint8)

    # Modern rapidocr v2/v3 RapidOCROutput-like object
    class FakeV2Output:
        boxes = np.array([[[20.0, 40.0], [180.0, 40.0], [180.0, 80.0], [20.0, 80.0]]])
        txts = ("立即生產",)
        scores = (0.97,)

    vision_v2 = VisionEngine(
        assets_dir=tmp_path,
        config=VisionConfig(enable_ocr=True, ocr_upscale_factor=2.0),
        ocr_backend=lambda _img: FakeV2Output(),
    )
    m_v2 = vision_v2.find_text(frame, "立即生產")
    assert m_v2 is not None
    assert m_v2.label == "立即生產"
    assert m_v2.x == 10 and m_v2.y == 20 and m_v2.width == 80 and m_v2.height == 20

    # Legacy rapidocr_onnxruntime (items, elapse) tuple
    legacy_out = (
        [[[[20.0, 40.0], [180.0, 40.0], [180.0, 80.0], [20.0, 80.0]], "發佈", 0.95]],
        [0.01],
    )
    vision_v1 = VisionEngine(
        assets_dir=tmp_path,
        config=VisionConfig(enable_ocr=True, ocr_upscale_factor=2.0),
        ocr_backend=lambda _img: legacy_out,
    )
    m_v1 = vision_v1.find_text(frame, "發佈")
    assert m_v1 is not None
    assert m_v1.label == "發佈"


def test_find_all_templates_multiscale_color(tmp_path: Path) -> None:
    icon = _make_distinct_icon((32, 32), color=(40, 210, 80))
    _save_png(tmp_path / "drop.png", icon)

    frame = np.full((1080, 608, 3), 25, dtype=np.uint8)
    # Place 1.0x copy and 1.35x zoomed copy (with brightness shift)
    frame[220:252, 100:132] = icon
    zoomed = cv2.resize(icon, (43, 43), interpolation=cv2.INTER_CUBIC)
    zoomed_bright = np.clip(zoomed.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    frame[520:563, 300:343] = zoomed_bright

    vision = VisionEngine(assets_dir=tmp_path, config=VisionConfig(enable_ocr=False))
    matches = vision.find_all_templates(
        frame,
        "drop.png",
        threshold=0.78,
        use_color=True,
        scales=[0.85, 1.0, 1.2, 1.35, 1.5],
        min_distance=30,
    )
    assert len(matches) == 2
    assert abs(matches[0].center[0] - 116) <= 3 and abs(matches[0].center[1] - 236) <= 3
    assert abs(matches[1].center[0] - 321) <= 3 and abs(matches[1].center[1] - 541) <= 3


def test_find_template_alpha_mask_ignores_background(tmp_path: Path) -> None:
    # Build a BGRA template: cyan diamond on transparent background
    bgra = np.zeros((40, 40, 4), dtype=np.uint8)
    pts = np.array([[20, 4], [36, 20], [20, 36], [4, 20]], dtype=np.int32)
    cv2.fillConvexPoly(bgra, pts, (220, 235, 160, 255))
    cv2.polylines(bgra, [pts], True, (25, 25, 25, 255), 2)
    cv2.imwrite(str(tmp_path / "masked_arrow.png"), bgra)

    vision = VisionEngine(assets_dir=tmp_path, config=VisionConfig(enable_ocr=False))

    # Flat uniform background with NO icon must not trigger NaN/Inf false positive
    flat_frame = np.full((1080, 608, 3), 180, dtype=np.uint8)
    assert vision.find_template(flat_frame, "masked_arrow.png", threshold=0.80, check_color=True) is None

    # Composite the opaque diamond over bright green grass + red/gray stripes
    frame = np.full((1080, 608, 3), (82, 176, 135), dtype=np.uint8)
    frame[10:80, 10:120] = (150, 150, 160)
    alpha_fg = bgra[:, :, 3] >= 128
    patch = frame[24:64, 18:58]
    patch[alpha_fg] = bgra[:, :, :3][alpha_fg]

    match = vision.find_template(
        frame,
        "masked_arrow.png",
        roi=[0.0, 0.0, 0.50, 0.25],
        threshold=0.90,
        check_color=True,
    )
    assert match is not None
    assert match.x == 18 and match.y == 24
    assert match.confidence >= 0.99


def test_template_match_multiscale_fallback_and_miss_diagnostics(tmp_path: Path) -> None:
    icon = _make_distinct_icon((48, 48))
    _save_png(tmp_path / "scales_test.png", icon)

    # Embed a 1.08x slightly larger icon on a 608x1080 frame (simulating DPI / window aspect drift)
    larger_icon = cv2.resize(icon, (52, 52), interpolation=cv2.INTER_CUBIC)
    frame = np.full((1080, 608, 3), 25, dtype=np.uint8)
    frame[820:872, 510:562] = larger_icon

    vision = VisionEngine(
        assets_dir=tmp_path,
        config=VisionConfig(enable_ocr=False),
        reference_size=(608, 1080),
    )

    # Single-scale 1.0 fails at strict 0.90 threshold and records miss diagnostics
    miss_match = vision.find_template(
        frame,
        "scales_test.png",
        roi=ROI(0.5, 0.5, 1.0, 1.0),
        threshold=0.90,
        check_color=True,
    )
    assert miss_match is None
    assert vision.last_template_miss is not None
    assert vision.last_template_miss["reason"] in ("below_threshold", "color_diff")
    assert "best_score" in vision.last_template_miss

    # Multi-scale fallback matches cleanly at ~1.08x and clears last_template_miss
    hit = vision.find_template(
        frame,
        "scales_test.png",
        roi=ROI(0.5, 0.5, 1.0, 1.0),
        threshold=0.90,
        check_color=True,
        scales=[1.0, 0.96, 1.04, 0.92, 1.08],
    )
    assert hit is not None
    assert hit.confidence >= 0.90
    assert abs(hit.center[0] - 536) <= 4
    assert abs(hit.center[1] - 846) <= 4
    assert vision.last_template_miss is None


