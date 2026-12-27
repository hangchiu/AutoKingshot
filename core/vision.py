"""Computer vision engine: template matching, OCR, and cooldown/state detection."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core.models import MatchResult, ROI, VisionConfig

logger = logging.getLogger(__name__)

# Patterns that indicate an active cooldown state or live countdown timer
DEFAULT_COOLDOWN_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\d{1,2}\s*:\s*\d{2}"),  # e.g. 05:23:10 or 12:34
    re.compile(r"\d+\s*[時小时]\s*\d*"),  # e.g. 12時30分
    re.compile(r"\d+\s*[分]\s*\d*\s*[秒]?"),  # e.g. 30分12秒
    re.compile(r"\d+\s*[hHmMsS]\s*\d*[mMsS]?"),  # e.g. 12h 30m
    re.compile(r"冷卻中|冷却中"),
]

# Static rule-description phrases (e.g. "冷卻時間：24小時") that must NOT be treated as active cooldown
_STATIC_COOLDOWN_RULE_RE = re.compile(
    r"冷卻時間|冷却时间|冷卻時長|冷却时长|冷卻間隔|冷却间隔"
)
_LIVE_COOLDOWN_OVERRIDE_RE = re.compile(r"冷卻中|冷却中|\d{1,2}\s*:\s*\d{2}")


def _normalize_text(text: str) -> str:
    """Strip whitespace and normalize common punctuation for reliable matching."""
    return re.sub(r"\s+", "", text).strip().lower()


class VisionEngine:
    """Provides OpenCV template matching, RapidOCR recognition, and state checks."""

    def __init__(
        self,
        assets_dir: str | Path,
        config: VisionConfig,
        reference_size: tuple[int, int] = (608, 1080),
        ocr_backend: Callable[[np.ndarray], list[tuple[list[list[float]], str, float]]]
        | None = None,
    ) -> None:
        self.assets_dir = Path(assets_dir)
        self.config = config
        self.reference_width, self.reference_height = reference_size
        self._template_cache: dict[Path, np.ndarray] = {}
        self._mask_cache: dict[Path, np.ndarray | None] = {}
        self._ocr_engine: Any = None
        self._ocr_initialized = False
        self._custom_ocr_backend = ocr_backend
        self.last_template_miss: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Template loading & scaling
    # ------------------------------------------------------------------
    def resolve_asset_path(self, template_rel_path: str | Path) -> Path:
        path = Path(template_rel_path)
        if path.is_absolute():
            return path
        return self.assets_dir / path

    def has_template(self, template_rel_path: str | Path) -> bool:
        return self.resolve_asset_path(template_rel_path).is_file()

    def load_template_with_mask(
        self, template_rel_path: str | Path
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Load template as BGR plus an optional binary mask (255=opaque, 0=transparent) for BGRA PNGs."""
        path = self.resolve_asset_path(template_rel_path)
        if path in self._template_cache:
            return self._template_cache[path], self._mask_cache.get(path)
        if not path.is_file():
            return None, None

        # Use numpy.fromfile + cv2.imdecode to handle non-ASCII Windows paths cleanly
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        if image is None:
            logger.warning("無法讀取範本圖片: %s", path)
            return None, None

        mask: np.ndarray | None = None
        if image.ndim == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            bgr = image[:, :, :3].copy()
            alpha = image[:, :, 3]
            if np.any(alpha < 128):
                mask = np.where(alpha >= 128, 255, 0).astype(np.uint8)
        else:
            bgr = image[:, :, :3].copy()

        self._template_cache[path] = bgr
        self._mask_cache[path] = mask
        return bgr, mask

    def load_template(self, template_rel_path: str | Path) -> np.ndarray | None:
        bgr, _ = self.load_template_with_mask(template_rel_path)
        return bgr

    def _scale_template_for_frame(
        self, template: np.ndarray, frame_shape: tuple[int, int]
    ) -> np.ndarray:
        frame_h, frame_w = frame_shape
        scale_x = frame_w / float(self.reference_width)
        scale_y = frame_h / float(self.reference_height)
        if abs(scale_x - 1.0) < 0.02 and abs(scale_y - 1.0) < 0.02:
            return template

        new_w = max(1, int(round(template.shape[1] * scale_x)))
        new_h = max(1, int(round(template.shape[0] * scale_y)))
        interp = cv2.INTER_AREA if scale_x < 1.0 else cv2.INTER_CUBIC
        return cv2.resize(template, (new_w, new_h), interpolation=interp)

    @staticmethod
    def _scale_mask_for_size(mask: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
        target_w, target_h = target_size
        if mask.shape[1] == target_w and mask.shape[0] == target_h:
            return mask
        resized = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        return np.where(resized >= 128, 255, 0).astype(np.uint8)

    # ------------------------------------------------------------------
    # Template Matching
    # ------------------------------------------------------------------
    def find_template(
        self,
        frame: np.ndarray,
        template_path: str | Path,
        roi: ROI | list[float] | None = None,
        threshold: float | None = None,
        check_color: bool = False,
        max_color_diff: float | None = None,
        scales: list[float] | tuple[float, ...] | None = None,
    ) -> MatchResult | None:
        """Find the best match of a template image inside `frame` (optionally within `roi`).

        If the template PNG contains transparent pixels (alpha < 128), masked BGR
        matching is used automatically so dynamic backgrounds behind floating UI
        icons do not affect match confidence or color checks.

        When `scales` is provided (e.g. `[0.92, 0.96, 1.0, 1.04, 1.08]`), scale `1.0` is
        evaluated first for zero overhead on exact-size frames; if it misses, the remaining
        scale factors are evaluated and the highest-scoring valid match is returned.
        """
        template, mask = self.load_template_with_mask(template_path)
        if template is None:
            self.last_template_miss = {
                "template": str(template_path),
                "reason": "missing_file",
            }
            return None

        frame_h, frame_w = frame.shape[:2]
        scaled_tpl = self._scale_template_for_frame(template, (frame_h, frame_w))
        base_h, base_w = scaled_tpl.shape[:2]
        base_mask = (
            self._scale_mask_for_size(mask, (base_w, base_h)) if mask is not None else None
        )

        roi_obj = roi if isinstance(roi, ROI) else ROI.from_list(roi)
        rx1, ry1, rx2, ry2 = roi_obj.to_pixels(frame_w, frame_h)
        crop = frame[ry1:ry2, rx1:rx2]

        min_score = (
            self.config.default_template_threshold if threshold is None else threshold
        )
        color_limit = (
            self.config.color_check_max_diff
            if max_color_diff is None
            else max_color_diff
        )

        # Always try 1.0 first when present so normal exact-size frames incur no extra cost
        ordered_scales: list[float] = []
        if scales:
            if any(abs(float(s) - 1.0) < 1e-6 for s in scales):
                ordered_scales.append(1.0)
            for s in scales:
                fs = float(s)
                if fs > 0 and all(abs(fs - prev) >= 1e-6 for prev in ordered_scales):
                    ordered_scales.append(fs)
        if not ordered_scales:
            ordered_scales = [1.0]

        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if base_mask is None else None

        best_match: MatchResult | None = None
        best_miss_score = -1.0
        best_miss_info: dict[str, Any] | None = None

        for idx, factor in enumerate(ordered_scales):
            if abs(factor - 1.0) < 1e-6:
                cand_tpl = scaled_tpl
                cand_mask = base_mask
            else:
                tw = max(1, int(round(base_w * factor)))
                th = max(1, int(round(base_h * factor)))
                interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_CUBIC
                cand_tpl = cv2.resize(scaled_tpl, (tw, th), interpolation=interp)
                cand_mask = (
                    self._scale_mask_for_size(base_mask, (tw, th))
                    if base_mask is not None
                    else None
                )

            tpl_h, tpl_w = cand_tpl.shape[:2]
            if crop.shape[0] < tpl_h or crop.shape[1] < tpl_w:
                continue

            if cand_mask is not None:
                mask3 = cv2.merge([cand_mask, cand_mask, cand_mask])
                result = cv2.matchTemplate(
                    crop, cand_tpl, cv2.TM_CCOEFF_NORMED, mask=mask3
                )
                # Zero-variance patches can yield NaN/Inf in masked CCOEFF_NORMED
                result = np.where(np.isfinite(result), result, 0.0)
            else:
                assert crop_gray is not None
                tpl_gray = cv2.cvtColor(cand_tpl, cv2.COLOR_BGR2GRAY)
                result = cv2.matchTemplate(crop_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)

            mx = rx1 + int(max_loc[0])
            my = ry1 + int(max_loc[1])
            score = float(max_val)

            if score < min_score:
                if score > best_miss_score:
                    best_miss_score = score
                    best_miss_info = {
                        "template": str(template_path),
                        "reason": "below_threshold",
                        "best_score": score,
                        "threshold": float(min_score),
                        "scale": factor,
                        "pos": (mx + tpl_w // 2, my + tpl_h // 2),
                    }
                continue

            if check_color:
                matched_patch = frame[my : my + tpl_h, mx : mx + tpl_w]
                color_diff = self.mean_color_difference(
                    matched_patch, cand_tpl, mask=cand_mask
                )
                if color_diff > color_limit:
                    logger.debug(
                        "範本 %s (scale=%.2f) 分數 %.3f 通過，但色差 %.1f > %.1f（可能為灰階/冷卻狀態）",
                        template_path,
                        factor,
                        score,
                        color_diff,
                        color_limit,
                    )
                    if score > best_miss_score:
                        best_miss_score = score
                        best_miss_info = {
                            "template": str(template_path),
                            "reason": "color_diff",
                            "best_score": score,
                            "threshold": float(min_score),
                            "scale": factor,
                            "pos": (mx + tpl_w // 2, my + tpl_h // 2),
                            "color_diff": color_diff,
                            "color_limit": float(color_limit),
                        }
                    continue

            candidate = MatchResult(
                x=mx,
                y=my,
                width=tpl_w,
                height=tpl_h,
                confidence=score,
                label=str(template_path),
                method="template",
            )
            # Fast-path: return immediately when primary 1.0 scale matches
            if idx == 0 and abs(factor - 1.0) < 1e-6:
                self.last_template_miss = None
                return candidate
            if best_match is None or candidate.confidence > best_match.confidence:
                best_match = candidate

        if best_match is not None:
            self.last_template_miss = None
            return best_match

        self.last_template_miss = best_miss_info or {
            "template": str(template_path),
            "reason": "crop_too_small",
        }
        if best_miss_info is not None:
            logger.debug(
                "範本 %s 比對失敗 (%s): best_score=%.3f, threshold=%.2f, scale=%.2f, pos=%s",
                template_path,
                best_miss_info["reason"],
                best_miss_info["best_score"],
                best_miss_info["threshold"],
                best_miss_info["scale"],
                best_miss_info["pos"],
            )
        return None

    def find_all_templates(
        self,
        frame: np.ndarray,
        template_path: str | Path,
        roi: ROI | list[float] | None = None,
        threshold: float | None = None,
        check_color: bool = False,
        max_color_diff: float | None = None,
        min_distance: int | None = None,
        max_matches: int = 30,
        use_color: bool = False,
        scales: list[float] | None = None,
    ) -> list[MatchResult]:
        """Find all non-overlapping occurrences of `template_path` inside `frame`.

        Supports optional 3-channel BGR matching (`use_color=True`, which preserves
        chromatic contrast while staying invariant to brightness/ripple shifts) and
        multi-scale search (`scales=[0.8, 1.0, 1.35, ...]`) with cross-scale NMS.
        """
        template = self.load_template(template_path)
        if template is None:
            return []

        frame_h, frame_w = frame.shape[:2]
        base_tpl = self._scale_template_for_frame(template, (frame_h, frame_w))
        base_h, base_w = base_tpl.shape[:2]

        roi_obj = roi if isinstance(roi, ROI) else ROI.from_list(roi)
        rx1, ry1, rx2, ry2 = roi_obj.to_pixels(frame_w, frame_h)
        crop = frame[ry1:ry2, rx1:rx2]

        min_score = (
            self.config.default_template_threshold if threshold is None else threshold
        )
        color_limit = (
            self.config.color_check_max_diff if max_color_diff is None else max_color_diff
        )

        crop_for_match = crop if use_color else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        scale_list = [float(s) for s in scales] if scales else [1.0]

        # Collect candidate hits across all scales: (score, mx, my, tpl_w, tpl_h, scaled_tpl)
        candidates: list[tuple[float, int, int, int, int, np.ndarray]] = []
        for mult in scale_list:
            if abs(mult - 1.0) < 0.01:
                scaled_tpl = base_tpl
            else:
                tw = max(4, int(round(base_w * mult)))
                th = max(4, int(round(base_h * mult)))
                interp = cv2.INTER_AREA if mult < 1.0 else cv2.INTER_CUBIC
                scaled_tpl = cv2.resize(base_tpl, (tw, th), interpolation=interp)

            tpl_h, tpl_w = scaled_tpl.shape[:2]
            if crop.shape[0] < tpl_h or crop.shape[1] < tpl_w:
                continue

            tpl_for_match = (
                scaled_tpl if use_color else cv2.cvtColor(scaled_tpl, cv2.COLOR_BGR2GRAY)
            )
            result = cv2.matchTemplate(crop_for_match, tpl_for_match, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(result >= min_score)
            if len(xs) == 0:
                continue

            scores = result[ys, xs]
            # Limit per-scale peaks before global NMS to keep high-overlap regions fast
            if len(scores) > 2000:
                top_idx = np.argpartition(-scores, 2000)[:2000]
                xs, ys, scores = xs[top_idx], ys[top_idx], scores[top_idx]

            for lx, ly, score in zip(xs, ys, scores):
                candidates.append(
                    (float(score), rx1 + int(lx), ry1 + int(ly), tpl_w, tpl_h, scaled_tpl)
                )

        if not candidates:
            return []

        candidates.sort(key=lambda c: c[0], reverse=True)
        nms_dist = (
            min_distance if min_distance is not None else max(12, min(base_w, base_h))
        )

        kept: list[MatchResult] = []
        for score, mx, my, tpl_w, tpl_h, scaled_tpl in candidates:
            cx = mx + tpl_w // 2
            cy = my + tpl_h // 2
            if any(
                abs(cx - m.center[0]) < nms_dist and abs(cy - m.center[1]) < nms_dist
                for m in kept
            ):
                continue

            if check_color:
                patch = frame[my : my + tpl_h, mx : mx + tpl_w]
                if self.mean_color_difference(patch, scaled_tpl) > color_limit:
                    continue

            kept.append(
                MatchResult(
                    x=mx,
                    y=my,
                    width=tpl_w,
                    height=tpl_h,
                    confidence=score,
                    label=str(template_path),
                    method="template",
                )
            )
            if len(kept) >= max_matches:
                break

        # Sort in natural reading order: row by row, then left to right
        row_bin = max(20, base_h)
        kept.sort(key=lambda m: (m.y // row_bin, m.x))
        return kept

    @staticmethod
    def mean_color_difference(
        img_a: np.ndarray,
        img_b: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> float:
        """Compute mean per-channel RGB/BGR difference between two equal-size patches."""
        if img_a.shape != img_b.shape:
            img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]))
        diff = np.abs(img_a.astype(np.float32) - img_b.astype(np.float32))
        if mask is not None:
            if mask.shape[:2] != img_a.shape[:2]:
                mask = cv2.resize(
                    mask, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            fg = mask >= 128
            if np.any(fg):
                return float(np.mean(diff[fg]))
        return float(np.mean(diff))

    # ------------------------------------------------------------------
    # OCR Recognition
    # ------------------------------------------------------------------
    def _ensure_ocr(self) -> Any:
        if self._custom_ocr_backend is not None:
            return self._custom_ocr_backend
        if self._ocr_initialized:
            return self._ocr_engine
        self._ocr_initialized = True
        if not self.config.enable_ocr:
            return None

        # Prefer modern `rapidocr` (supports Python 3.11-3.14), fall back to legacy `rapidocr_onnxruntime`
        for mod_name in ("rapidocr", "rapidocr_onnxruntime"):
            try:
                module = __import__(mod_name, fromlist=["RapidOCR"])
                rapid_cls = getattr(module, "RapidOCR")
                self._ocr_engine = rapid_cls()
                logger.info("RapidOCR 引擎初始化完成 (%s)。", mod_name)
                return self._ocr_engine
            except ImportError:
                continue
            except Exception as exc:
                logger.warning("RapidOCR (%s) 初始化失敗: %s", mod_name, exc)
                self._ocr_engine = None
                return None

        logger.warning(
            "未安裝 rapidocr / onnxruntime（註：Python 3.15 尚無 onnxruntime wheel），"
            "OCR 辨識已停用，將僅使用 OpenCV 範本比對與飽和度偵測。"
        )
        self._ocr_engine = None
        return None

    @staticmethod
    def _extract_ocr_items(
        raw_output: Any,
    ) -> list[tuple[Any, str, float]]:
        """Normalize output from rapidocr v2/v3 (RapidOCROutput) or legacy tuple format."""
        if raw_output is None:
            return []

        # Modern `rapidocr` returns RapidOCROutput with .boxes / .txts / .scores
        if hasattr(raw_output, "txts") and hasattr(raw_output, "boxes"):
            boxes = raw_output.boxes
            txts = raw_output.txts
            scores = getattr(raw_output, "scores", None)
            if boxes is None or txts is None:
                return []
            if scores is None:
                scores = [1.0] * len(txts)
            return [
                (box, str(txt), float(score))
                for box, txt, score in zip(boxes, txts, scores)
            ]

        # Legacy `rapidocr_onnxruntime` returns (items, elapse) where items is [[box, text, score], ...]
        if isinstance(raw_output, tuple):
            items = raw_output[0]
        else:
            items = raw_output
        if not items:
            return []
        return [(item[0], str(item[1]), float(item[2])) for item in items]

    def scan_texts(
        self,
        frame: np.ndarray,
        roi: ROI | list[float] | None = None,
        upscale: float | None = None,
    ) -> list[MatchResult]:
        """Run OCR over `frame` (or `roi`) and return all recognized text boxes."""
        engine = self._ensure_ocr()
        if engine is None:
            return []

        frame_h, frame_w = frame.shape[:2]
        roi_obj = roi if isinstance(roi, ROI) else ROI.from_list(roi)
        rx1, ry1, rx2, ry2 = roi_obj.to_pixels(frame_w, frame_h)
        crop = frame[ry1:ry2, rx1:rx2]

        scale = self.config.ocr_upscale_factor if upscale is None else upscale
        if scale > 1.0:
            crop_for_ocr = cv2.resize(
                crop,
                (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            crop_for_ocr = crop
            scale = 1.0

        if self._custom_ocr_backend is not None:
            raw_items = self._extract_ocr_items(self._custom_ocr_backend(crop_for_ocr))
        else:
            raw_items = self._extract_ocr_items(engine(crop_for_ocr))

        if not raw_items:
            return []

        matches: list[MatchResult] = []
        for box, text, score in raw_items:
            xs = [float(pt[0]) / scale for pt in box]
            ys = [float(pt[1]) / scale for pt in box]
            bx1 = rx1 + int(round(min(xs)))
            by1 = ry1 + int(round(min(ys)))
            bx2 = rx1 + int(round(max(xs)))
            by2 = ry1 + int(round(max(ys)))
            matches.append(
                MatchResult(
                    x=bx1,
                    y=by1,
                    width=max(1, bx2 - bx1),
                    height=max(1, by2 - by1),
                    confidence=score,
                    label=text.strip(),
                    method="ocr",
                )
            )
        return matches

    def find_text(
        self,
        frame: np.ndarray,
        target_texts: str | list[str],
        roi: ROI | list[float] | None = None,
        exact: bool = False,
        min_confidence: float = 0.5,
    ) -> MatchResult | None:
        """Find the best OCR match containing (or equal to) any target keyword."""
        targets = [target_texts] if isinstance(target_texts, str) else list(target_texts)
        norm_targets = [_normalize_text(t) for t in targets if t]
        if not norm_targets:
            return None

        best: MatchResult | None = None
        for m in self.scan_texts(frame, roi=roi):
            if m.confidence < min_confidence:
                continue
            norm_label = _normalize_text(m.label)
            matched = any(
                (norm_label == t if exact else t in norm_label) for t in norm_targets
            )
            if matched and (best is None or m.confidence > best.confidence):
                best = m
        return best

    # ------------------------------------------------------------------
    # Color, Saturation & Cooldown State Detection
    # ------------------------------------------------------------------
    @staticmethod
    def compute_region_saturation(
        frame: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> float:
        """Return mean HSV saturation (0..255) for a pixel region (x1, y1, x2, y2)."""
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(box[0])))
        y1 = max(0, min(h - 1, int(box[1])))
        x2 = max(x1 + 1, min(w, int(box[2])))
        y2 = max(y1 + 1, min(h, int(box[3])))
        patch = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        return float(np.mean(hsv[:, :, 1]))

    @staticmethod
    def count_red_badge_pixels(
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        min_saturation: int = 120,
        min_value: int = 120,
    ) -> int:
        """Count vivid red notification badge pixels (e.g. unread dots/pills) inside `box`."""
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(box[0])))
        y1 = max(0, min(h - 1, int(box[1])))
        x2 = max(x1 + 1, min(w, int(box[2])))
        y2 = max(y1 + 1, min(h, int(box[3])))
        patch = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        low_red = cv2.inRange(
            hsv,
            np.array([0, min_saturation, min_value], dtype=np.uint8),
            np.array([12, 255, 255], dtype=np.uint8),
        )
        high_red = cv2.inRange(
            hsv,
            np.array([165, min_saturation, min_value], dtype=np.uint8),
            np.array([180, 255, 255], dtype=np.uint8),
        )
        return int(np.count_nonzero(cv2.bitwise_or(low_red, high_red)))

    @classmethod
    def has_red_badge(
        cls,
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        min_pixels: int = 20,
        min_saturation: int = 120,
        min_value: int = 120,
    ) -> tuple[bool, int]:
        """Return (has_badge, red_pixel_count) for unread red badges inside `box`."""
        count = cls.count_red_badge_pixels(
            frame, box, min_saturation=min_saturation, min_value=min_value
        )
        return count >= min_pixels, count

    @staticmethod
    def is_cooldown_text(text: str) -> bool:
        """Return True if OCR text looks like an active cooldown label or live countdown timer.

        Excludes static rule descriptions such as '冷卻時間：24小時'.
        """
        if not text:
            return False
        if _STATIC_COOLDOWN_RULE_RE.search(text) and not _LIVE_COOLDOWN_OVERRIDE_RE.search(text):
            return False
        return any(pattern.search(text) for pattern in DEFAULT_COOLDOWN_PATTERNS)

    def detect_cooldown_in_box(
        self,
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        saturation_threshold: float = 42.0,
        use_saturation: bool = True,
        use_ocr_timer: bool = True,
    ) -> tuple[bool, str]:
        """Determine whether a UI card/button region is currently on cooldown.

        Returns:
            (is_cooldown, reason)
        """
        frame_h, frame_w = frame.shape[:2]
        x1 = max(0, min(frame_w - 1, int(box[0])))
        y1 = max(0, min(frame_h - 1, int(box[1])))
        x2 = max(x1 + 1, min(frame_w, int(box[2])))
        y2 = max(y1 + 1, min(frame_h, int(box[3])))

        if use_ocr_timer:
            roi = ROI(
                x1=x1 / frame_w,
                y1=y1 / frame_h,
                x2=x2 / frame_w,
                y2=y2 / frame_h,
            )
            texts = self.scan_texts(frame, roi=roi)
            for item in texts:
                if self.is_cooldown_text(item.label):
                    return True, f"OCR 偵測到冷卻計時/字樣: '{item.label}'"

        if use_saturation:
            sat = self.compute_region_saturation(frame, (x1, y1, x2, y2))
            if sat < saturation_threshold:
                return (
                    True,
                    f"區域飽和度偏低 ({sat:.1f} < {saturation_threshold:.1f}，研判為灰階冷卻中)",
                )

        return False, "未偵測到冷卻特徵（研判為可使用）"

    # ------------------------------------------------------------------
    # Debugging utilities
    # ------------------------------------------------------------------
    def save_debug_frame(
        self,
        frame: np.ndarray,
        name: str,
        matches: list[MatchResult] | None = None,
    ) -> Path:
        out_dir = Path(self.config.debug_save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        canvas = frame.copy()
        for m in matches or []:
            cv2.rectangle(canvas, (m.x, m.y), (m.x + m.width, m.y + m.height), (0, 255, 0), 2)
            cv2.putText(
                canvas,
                f"{m.method}:{m.confidence:.2f}",
                (m.x, max(12, m.y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
            )
        out_path = out_dir / f"{name}.png"
        ok, encoded = cv2.imencode(".png", canvas)
        if ok:
            out_path.write_bytes(encoded.tobytes())
        return out_path
