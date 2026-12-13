"""Creative content and media analysis over cutoff-filtered case evidence.

Image and video files are read only. Pillow supplies image metadata and OpenCV
supplies video metadata/frames. A vision-capable observer can be injected by a
host application; without one, this module reports metadata and explicitly
marks visual content analysis as not performed.
"""

from __future__ import annotations

import base64
import math
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

try:
    from PIL import Image, UnidentifiedImageError
except ImportError:  # pragma: no cover - reported as an inspection status
    Image = None  # type: ignore[assignment,misc]
    UnidentifiedImageError = OSError  # type: ignore[assignment,misc]

try:
    import cv2
except ImportError:  # pragma: no cover - reported as an inspection status
    cv2 = None  # type: ignore[assignment]

from config import resolve_repo_root
from evidence import EvidenceEngine
from metrics import MetricsEngine


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("install", re.compile(r"\b(?:install|download)\b", re.IGNORECASE)),
    ("purchase", re.compile(r"\b(?:shop|buy|order|purchase|checkout|sold)\b", re.IGNORECASE)),
    ("signup", re.compile(r"\b(?:sign\s*up|register|create\s+(?:an?\s+)?account)\b", re.IGNORECASE)),
    ("learn", re.compile(r"\b(?:learn\s+more|discover|explore|read\s+more)\b", re.IGNORECASE)),
    ("book", re.compile(r"\b(?:book|reserve|schedule)\b", re.IGNORECASE)),
    ("try", re.compile(r"\b(?:try|test|run)\b", re.IGNORECASE)),
    ("apply", re.compile(r"\bapply\b", re.IGNORECASE)),
    ("subscribe", re.compile(r"\b(?:subscribe|join)\b", re.IGNORECASE)),
)
_STOP_WORDS = {
    "about", "after", "also", "and", "are", "before", "both", "can", "for",
    "from", "have", "into", "more", "that", "the", "their", "then", "this",
    "through", "with", "your", "you", "when", "where", "which", "while",
}


class CreativeError(ValueError):
    """Raised when creative evidence is malformed beyond safe processing."""


VisionObserver = Callable[[bytes, dict[str, Any]], Any]


def _records(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(item) for item in value if isinstance(item, dict)]


def _strings(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    return sorted({str(item) for item in value if item is not None})


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _action_categories(text: str) -> set[str]:
    return {category for category, pattern in _ACTION_PATTERNS if pattern.search(text)}


def _word_tokens(text: str) -> set[str]:
    return {
        token.casefold()
        for token in re.findall(r"[\w']+", text, flags=re.UNICODE)
        if len(token) > 2 and token.casefold() not in _STOP_WORDS
    }


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if part.strip()]


def _is_client_ad(ad: dict[str, Any], campaign_id: Any) -> bool:
    source = str(ad.get("ad_source") or "").strip().casefold()
    return (
        campaign_id is not None
        and str(ad.get("campaign_id")) == str(campaign_id)
        and source == "campaign"
        and ad.get("ad_id") is not None
    )


def _timestamp(milliseconds: Any) -> str | None:
    value = _number(milliseconds)
    if value is None or value < 0:
        return None
    total_seconds = value / 1000
    minutes = int(total_seconds // 60)
    seconds = total_seconds - minutes * 60
    if abs(seconds - round(seconds)) < 0.0005:
        return f"{minutes:02d}:{int(round(seconds)):02d}"
    return f"{minutes:02d}:{seconds:05.2f}".rstrip("0").rstrip(".")


class CreativeEngine:
    """Analyze ad copy, source media, linked segment data, and comparisons.

    ``get_case_creative`` obtains evidence through EvidenceEngine, so reports,
    comparisons, and video segments obey that request's ``as_of`` cutoff.
    ``analyze`` accepts already-filtered evidence for tests or orchestration.
    """

    def __init__(
        self,
        evidence_engine: EvidenceEngine | None = None,
        metrics_engine: MetricsEngine | None = None,
        *,
        data_access: Any | None = None,
        repo_root: str | Path | None = None,
        vision_observer: VisionObserver | None = None,
    ) -> None:
        if data_access is not None and (evidence_engine is not None or metrics_engine is not None):
            raise ValueError("Pass data_access or prebuilt engines, not both.")
        if metrics_engine is not None and evidence_engine is not None:
            if metrics_engine.evidence_engine not in (None, evidence_engine):
                raise ValueError("The metrics and evidence engines must use the same evidence engine.")
        self._repo_root = resolve_repo_root(repo_root)
        self.dataset_dir = self._repo_root / "dataset"
        self.vision_observer = vision_observer
        self.evidence_engine = evidence_engine
        self.metrics_engine = metrics_engine
        self._owns_evidence_engine = evidence_engine is None and metrics_engine is None and data_access is None
        if data_access is not None:
            self.evidence_engine = EvidenceEngine(data_access=data_access)
            self.metrics_engine = MetricsEngine(evidence_engine=self.evidence_engine)
        elif self.evidence_engine is not None and self.metrics_engine is None:
            self.metrics_engine = MetricsEngine(evidence_engine=self.evidence_engine)
        elif self.evidence_engine is None and self.metrics_engine is not None:
            self.evidence_engine = self.metrics_engine.evidence_engine

    def __enter__(self) -> "CreativeEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_evidence_engine and self.evidence_engine is not None:
            self.evidence_engine.close()

    def _ensure_engines(self) -> tuple[EvidenceEngine, MetricsEngine]:
        if self.evidence_engine is None:
            self.evidence_engine = EvidenceEngine(repo_root=self._repo_root)
        if self.metrics_engine is None:
            self.metrics_engine = MetricsEngine(evidence_engine=self.evidence_engine)
        return self.evidence_engine, self.metrics_engine

    def get_case_creative(
        self,
        case_id: str,
        *,
        sample: bool = False,
        include_frame_data: bool = False,
    ) -> dict[str, Any] | None:
        evidence_engine, metrics_engine = self._ensure_engines()
        evidence = evidence_engine.get_case_evidence(case_id, sample=sample)
        if evidence is None:
            return None
        return self.analyze(
            evidence,
            metrics_engine.calculate(evidence),
            include_frame_data=include_frame_data,
        )

    def resolve_media_path(self, media_path: Any) -> Path | None:
        """Resolve one catalog path under dataset; reject absolute/traversal paths."""
        if not isinstance(media_path, str) or not media_path.strip():
            return None
        normalized = media_path.strip().replace("\\", "/")
        windows_path = PureWindowsPath(normalized)
        posix_path = PurePosixPath(normalized)
        if windows_path.is_absolute() or windows_path.drive or posix_path.is_absolute():
            return None
        try:
            root = self.dataset_dir.resolve()
            candidate = (root / Path(*posix_path.parts)).resolve()
        except OSError:
            return None
        try:
            candidate.relative_to(root)
        except ValueError:
            return None
        return candidate

    def analyze(
        self,
        evidence: dict[str, Any],
        metrics: dict[str, Any] | None = None,
        *,
        include_frame_data: bool = False,
    ) -> dict[str, Any]:
        """Return creative findings and schema-shaped recommendations.

        The evidence argument must come from EvidenceEngine or an equivalent
        cutoff-filtered source. This method never opens databases or writes media.
        """
        if not isinstance(evidence, dict) or not isinstance(evidence.get("request"), dict):
            raise CreativeError("Evidence must contain a request dictionary.")
        if metrics is None:
            if self.metrics_engine is None:
                self.metrics_engine = MetricsEngine()
            metrics = self.metrics_engine.calculate(evidence)
        if not isinstance(metrics, dict):
            raise CreativeError("Metrics must be a dictionary from MetricsEngine.")

        request = dict(evidence["request"])
        campaign_id = request.get("campaign_id")
        raw_ads = _records(evidence.get("ads"))
        client_ads = [ad for ad in raw_ads if _is_client_ad(ad, campaign_id)]
        excluded_ads = [
            {
                "ad_id": ad.get("ad_id"),
                "brand": ad.get("brand"),
                "ad_source": ad.get("ad_source"),
                "reason": "peer_or_noncampaign_ad_excluded_from_client_recommendations",
            }
            for ad in raw_ads
            if ad not in client_ads
        ]
        client_by_id = {str(ad["ad_id"]): ad for ad in client_ads}
        deliveries = _records(evidence.get("deliveries"))
        delivery_by_id = {
            str(row["delivery_id"]): row
            for row in deliveries
            if row.get("delivery_id") is not None
        }
        metrics_by_ad: dict[str, list[dict[str, Any]]] = {}
        for placement in _records(metrics.get("placements")):
            ad_id = placement.get("ad_id")
            if ad_id is not None:
                metrics_by_ad.setdefault(str(ad_id), []).append(placement)

        ad_results: list[dict[str, Any]] = []
        media_by_ad_path: dict[tuple[str, str], dict[str, Any]] = {}
        for ad in sorted(client_ads, key=lambda row: str(row.get("ad_id"))):
            ad_id = str(ad["ad_id"])
            paths = self._media_paths(ad.get("media_path"))
            media_rows = [
                self._inspect_media_path(
                    ad_id=ad_id,
                    media_path=path,
                    include_frame_data=include_frame_data,
                )
                for path in paths
            ]
            for media_row in media_rows:
                media_by_ad_path[(ad_id, media_row["media_path"])] = media_row
            ad_results.append(
                {
                    "ad_id": ad_id,
                    "campaign_id": ad.get("campaign_id"),
                    "brand": ad.get("brand"),
                    "ad_source": ad.get("ad_source"),
                    "ad_copy": ad.get("ad_copy"),
                    "cta": ad.get("cta"),
                    "media_paths": paths,
                    "copy_analysis": self._copy_analysis(ad, request, evidence.get("campaign_brief")),
                    "media": media_rows,
                    "placement_metrics": metrics_by_ad.get(ad_id, []),
                }
            )

        segments = self._associate_segments(
            evidence=evidence,
            client_by_id=client_by_id,
            delivery_by_id=delivery_by_id,
        )
        frames = self._extract_representative_frames(
            evidence=evidence,
            client_by_id=client_by_id,
            delivery_by_id=delivery_by_id,
            media_by_ad_path=media_by_ad_path,
            include_frame_data=include_frame_data,
        )
        comparison_reviews = self._comparison_reviews(metrics, evidence)
        recommendations, support, blocked = self._recommendations(
            evidence=evidence,
            metrics=metrics,
            request=request,
            client_ads=client_ads,
            client_by_id=client_by_id,
            delivery_by_id=delivery_by_id,
            segments=segments,
            comparison_reviews=comparison_reviews,
        )
        peer_benchmarks = self._peer_benchmarks(raw_ads, request)

        return {
            "case_id": request.get("case_id") or evidence.get("case_id"),
            "campaign_id": campaign_id,
            "as_of": evidence.get("as_of") or request.get("as_of"),
            "ads": ad_results,
            "excluded_ads": excluded_ads,
            "peer_benchmarks": peer_benchmarks,
            "video_segments": segments,
            "video_frames": frames,
            "comparisons": comparison_reviews,
            "creative_recommendations": recommendations,
            "recommendation_support": support,
            "blocked_recommendations": blocked,
            "evidence_refs": self._unique_evidence_refs(support),
            "visual_analysis": {
                "status": "observer_configured" if self.vision_observer else "metadata_only",
                "observer": getattr(self.vision_observer, "__name__", None) if self.vision_observer else None,
                "note": (
                    "A caller-supplied observer inspected image bytes/frames."
                    if self.vision_observer
                    else "No vision observer is configured; image/video content claims are not made."
                ),
            },
            "interpretation_limits": [
                "Video segment CTA counts/rates describe engagement within that interval, not overall campaign performance.",
                "A/B results are attributed only to the randomized arm bundle and recorded conditions; individual creative elements are not credited when multiple elements changed.",
                "Copy/CTA alignment and readability are deterministic language heuristics, not a human clarity or brand-safety review.",
            ],
        }

    @staticmethod
    def _media_paths(raw: Any) -> list[str]:
        if isinstance(raw, str):
            values = raw.splitlines()
        elif isinstance(raw, (list, tuple)):
            values = [str(value) for value in raw if value is not None]
        else:
            return []
        result: list[str] = []
        seen: set[str] = set()
        for value in values:
            path = value.strip().replace("\\", "/")
            if path and path not in seen:
                seen.add(path)
                result.append(path)
        return result

    def _inspect_media_path(
        self, *, ad_id: str, media_path: str, include_frame_data: bool
    ) -> dict[str, Any]:
        path = self.resolve_media_path(media_path)
        common = {"ad_id": ad_id, "media_path": media_path}
        if path is None:
            return {**common, "media_type": "unknown", "status": "invalid_path", "error": "Path is absolute or escapes dataset/."}
        if not path.is_file():
            return {**common, "media_type": self._media_type(path), "status": "missing", "error": "Media file does not exist."}
        suffix = path.suffix.casefold()
        try:
            size_bytes = path.stat().st_size
        except OSError as exc:
            return {**common, "media_type": self._media_type(path), "status": "unreadable", "error": str(exc)}
        if suffix in IMAGE_EXTENSIONS:
            return self._inspect_image(path, common, size_bytes)
        if suffix in VIDEO_EXTENSIONS:
            return self._inspect_video(path, common, size_bytes)
        return {**common, "media_type": "unknown", "status": "unsupported_type", "size_bytes": size_bytes}

    @staticmethod
    def _media_type(path: Path) -> str:
        if path.suffix.casefold() in IMAGE_EXTENSIONS:
            return "image"
        if path.suffix.casefold() in VIDEO_EXTENSIONS:
            return "video"
        return "unknown"

    def _inspect_image(
        self, path: Path, common: dict[str, Any], size_bytes: int
    ) -> dict[str, Any]:
        if Image is None:
            return {**common, "media_type": "image", "status": "inspection_unavailable", "size_bytes": size_bytes, "error": "Pillow is not installed."}
        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                image_format = image.format
                mode = image.mode
                frame_count = int(getattr(image, "n_frames", 1))
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            return {**common, "media_type": "image", "status": "unreadable", "size_bytes": size_bytes, "error": str(exc)}
        try:
            content = path.read_bytes()
        except OSError as exc:
            return {**common, "media_type": "image", "status": "unreadable", "size_bytes": size_bytes, "error": str(exc)}
        vision = self._observe_visual(content, {**common, "media_type": "image", "width": width, "height": height})
        return {
            **common,
            "media_type": "image",
            "status": "readable",
            "size_bytes": size_bytes,
            "format": image_format,
            "width": width,
            "height": height,
            "aspect_ratio": round(width / height, 6) if height else None,
            "mode": mode,
            "frame_count": frame_count,
            "visual_analysis": vision,
        }

    @staticmethod
    def _inspect_video(
        path: Path, common: dict[str, Any], size_bytes: int
    ) -> dict[str, Any]:
        if cv2 is None:
            return {**common, "media_type": "video", "status": "inspection_unavailable", "size_bytes": size_bytes, "error": "OpenCV is not installed."}
        try:
            capture = cv2.VideoCapture(str(path))
        except Exception as exc:  # codec/build-specific OpenCV failures
            return {**common, "media_type": "video", "status": "unreadable", "size_bytes": size_bytes, "error": str(exc)}
        try:
            if not capture.isOpened():
                return {**common, "media_type": "video", "status": "unreadable", "size_bytes": size_bytes, "error": "OpenCV could not open the video."}
            fps = _number(capture.get(cv2.CAP_PROP_FPS))
            frame_count = _number(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = _number(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = _number(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps and fps > 0 and frame_count is not None else None
            return {
                **common,
                "media_type": "video",
                "status": "readable",
                "size_bytes": size_bytes,
                "container": path.suffix.lstrip(".").casefold(),
                "fps": fps,
                "frame_count": int(frame_count) if frame_count is not None else None,
                "width": int(width) if width is not None else None,
                "height": int(height) if height is not None else None,
                "aspect_ratio": round(width / height, 6) if width and height else None,
                "duration_seconds": round(duration, 3) if duration is not None else None,
            }
        except Exception as exc:  # OpenCV errors vary by codec/build
            return {**common, "media_type": "video", "status": "unreadable", "size_bytes": size_bytes, "error": str(exc)}
        finally:
            capture.release()

    def _observe_visual(self, content: bytes, context: dict[str, Any]) -> dict[str, Any]:
        if self.vision_observer is None:
            return {"status": "not_performed", "observations": [], "reason": "No vision observer is configured."}
        try:
            result = self.vision_observer(content, dict(context))
        except Exception as exc:
            return {"status": "observer_failed", "observations": [], "reason": str(exc)}
        return {"status": "completed", "observations": result}

    def _associate_segments(
        self,
        *,
        evidence: dict[str, Any],
        client_by_id: dict[str, dict[str, Any]],
        delivery_by_id: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for segment in _records(evidence.get("video_segment_metrics")):
            delivery_id = segment.get("delivery_id")
            delivery = delivery_by_id.get(str(delivery_id)) if delivery_id is not None else None
            if not delivery or delivery.get("ad_id") is None:
                continue
            ad_id = str(delivery["ad_id"])
            ad = client_by_id.get(ad_id)
            if ad is None:
                continue
            starts = _number(segment.get("playbacks_at_start"))
            clicks = _number(segment.get("cta_clicks"))
            rate = clicks / starts * 100 if starts is not None and starts > 0 and clicks is not None else None
            output.append(
                {
                    **segment,
                    "ad_id": ad_id,
                    "media_paths": self._media_paths(ad.get("media_path")),
                    "cta_click_rate_per_100_starts": round(rate, 4) if rate is not None else None,
                    "metric_scope": "segment_engagement_only",
                }
            )
        return output

    def _extract_representative_frames(
        self,
        *,
        evidence: dict[str, Any],
        client_by_id: dict[str, dict[str, Any]],
        delivery_by_id: dict[str, dict[str, Any]],
        media_by_ad_path: dict[tuple[str, str], dict[str, Any]],
        include_frame_data: bool,
    ) -> list[dict[str, Any]]:
        segments_by_delivery: dict[str, list[dict[str, Any]]] = {}
        for segment in _records(evidence.get("video_segment_metrics")):
            if segment.get("delivery_id") is not None:
                segments_by_delivery.setdefault(str(segment["delivery_id"]), []).append(segment)
        tests_by_delivery: dict[str, list[dict[str, Any]]] = {}
        for test in _records(evidence.get("ab_tests")):
            if test.get("delivery_id") is not None:
                tests_by_delivery.setdefault(str(test["delivery_id"]), []).append(test)

        frames: list[dict[str, Any]] = []
        for delivery in sorted(
            _records(evidence.get("deliveries")),
            key=lambda row: str(row.get("delivery_id") or ""),
        ):
            delivery_id = delivery.get("delivery_id")
            ad_id_value = delivery.get("ad_id")
            if delivery_id is None or ad_id_value is None:
                continue
            delivery_id, ad_id = str(delivery_id), str(ad_id_value)
            ad = client_by_id.get(ad_id)
            if ad is None:
                continue
            video_paths = [
                path for path in self._media_paths(ad.get("media_path"))
                if Path(path).suffix.casefold() in VIDEO_EXTENSIONS
            ]
            if not video_paths:
                continue
            linked_segments = segments_by_delivery.get(delivery_id, [])
            for media_path in video_paths:
                media_meta = media_by_ad_path.get((ad_id, media_path), {})
                duration_ms = _number(media_meta.get("duration_seconds"))
                duration_ms = duration_ms * 1000 if duration_ms is not None else None
                frame_requests: list[tuple[float, dict[str, Any] | None]] = []
                if linked_segments:
                    for segment in linked_segments:
                        start = _number(segment.get("segment_start_ms"))
                        end = _number(segment.get("segment_end_ms"))
                        if start is None or end is None or end <= start:
                            continue
                        midpoint = (start + end) / 2
                        if duration_ms is not None and midpoint > duration_ms:
                            continue
                        frame_requests.append((midpoint, segment))
                elif duration_ms is not None and duration_ms > 0:
                    frame_requests.append((duration_ms / 2, None))

                for requested_ms, segment in frame_requests:
                    frame = self._read_video_frame(
                        media_path=media_path,
                        requested_ms=requested_ms,
                        ad_id=ad_id,
                        delivery_id=delivery_id,
                        segment=segment,
                        tests=tests_by_delivery.get(delivery_id, []),
                        include_frame_data=include_frame_data,
                    )
                    frames.append(frame)
        return frames

    def _read_video_frame(
        self,
        *,
        media_path: str,
        requested_ms: float,
        ad_id: str,
        delivery_id: str,
        segment: dict[str, Any] | None,
        tests: list[dict[str, Any]],
        include_frame_data: bool,
    ) -> dict[str, Any]:
        segment_id = segment.get("segment_report_id") if segment else None
        ids = {
            "ad_id": [ad_id],
            "delivery_id": [delivery_id],
            "video_segment_report_ids": [str(segment_id)] if segment_id is not None else [],
            "comparison_ids": _strings([test.get("comparison_id") for test in tests]),
            "arm_ids": _strings([test.get("arm_id") for test in tests]),
        }
        common = {
            "ad_id": ad_id,
            "delivery_id": delivery_id,
            "media_path": media_path,
            "segment_report_id": segment_id,
            "segment_start_ms": segment.get("segment_start_ms") if segment else None,
            "segment_end_ms": segment.get("segment_end_ms") if segment else None,
            "timestamp_ms": round(requested_ms),
            "timestamp": _timestamp(requested_ms),
            "evidence_ids": ids,
        }
        path = self.resolve_media_path(media_path)
        if path is None:
            return {**common, "status": "invalid_path", "error": "Video path is absolute or escapes dataset/."}
        if cv2 is None:
            return {**common, "status": "extraction_unavailable", "error": "OpenCV is not installed."}
        try:
            capture = cv2.VideoCapture(str(path))
        except Exception as exc:  # codec/build-specific OpenCV failures
            return {**common, "status": "extraction_failed", "error": str(exc)}
        try:
            if not capture.isOpened():
                return {**common, "status": "extraction_failed", "error": "OpenCV could not open the video."}
            capture.set(cv2.CAP_PROP_POS_MSEC, requested_ms)
            ok, frame = capture.read()
            if not ok or frame is None:
                return {**common, "status": "extraction_failed", "error": "No frame was decoded at the requested timestamp."}
            success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if not success:
                return {**common, "status": "extraction_failed", "error": "OpenCV could not encode the extracted frame."}
            jpeg = encoded.tobytes()
            observer_context = {
                **common,
                "media_type": "video_frame",
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
            }
            result = {
                **common,
                "status": "extracted",
                "width": observer_context["width"],
                "height": observer_context["height"],
                "visual_analysis": self._observe_visual(jpeg, observer_context),
            }
            if include_frame_data:
                result["image_data_base64"] = base64.b64encode(jpeg).decode("ascii")
                result["image_mime_type"] = "image/jpeg"
            return result
        except Exception as exc:  # OpenCV errors vary by codec/build
            return {**common, "status": "extraction_failed", "error": str(exc)}
        finally:
            capture.release()

    @staticmethod
    def _copy_analysis(
        ad: dict[str, Any], request: dict[str, Any], brief: Any
    ) -> dict[str, Any]:
        copy_text = str(ad.get("ad_copy") or "").strip()
        cta_text = str(ad.get("cta") or "").strip()
        sentences = _sentences(copy_text)
        counts = [len(re.findall(r"[\w']+", sentence, flags=re.UNICODE)) for sentence in sentences]
        context = " ".join(
            str(value or "")
            for value in (request.get("success_event"), request.get("question"), (brief or {}).get("text") if isinstance(brief, dict) else "")
        )
        copy_actions = _action_categories(copy_text)
        cta_actions = _action_categories(cta_text)
        context_actions = _action_categories(context)
        if not cta_text:
            relevance_status = "unknown_no_catalog_cta"
            relevance_reason = "The catalog has no CTA label; a platform-level button may still exist."
        elif not cta_actions:
            relevance_status = "unknown_unclassified_cta"
            relevance_reason = "The CTA wording is outside the deterministic action vocabulary."
        elif cta_actions & (copy_actions | context_actions):
            relevance_status = "heuristic_alignment_signal"
            relevance_reason = "The CTA action category appears in the ad copy or request success context."
        else:
            relevance_status = "possible_mismatch_needs_review"
            relevance_reason = "No matching action category was found in the copy or request context; this is a heuristic signal only."

        brand = str(ad.get("brand") or "").strip()
        return {
            "status": "heuristic_only",
            "facts": {
                "word_count": sum(counts),
                "sentence_count": len(sentences),
                "words_per_sentence": round(sum(counts) / len(counts), 2) if counts else None,
                "longest_sentence_words": max(counts) if counts else None,
                "first_sentence": sentences[0] if sentences else None,
                "brand_name_appears_in_copy": bool(brand and brand.casefold() in copy_text.casefold()),
                "recognized_copy_action_categories": sorted(copy_actions),
                "recognized_cta_action_categories": sorted(cta_actions),
            },
            "cta_relevance": {
                "status": relevance_status,
                "reason": relevance_reason,
                "method": "keyword-category overlap; not a semantic or performance judgment",
            },
            "clarity_note": (
                "Sentence length and action-word presence are measurable signals; they do not establish that a person understood the message."
            ),
        }

    @staticmethod
    def _comparison_reviews(
        metrics: dict[str, Any], evidence: dict[str, Any]
    ) -> list[dict[str, Any]]:
        raw_by_id: dict[str, list[dict[str, Any]]] = {}
        for row in _records(evidence.get("ab_tests")):
            comparison_id = row.get("comparison_id")
            if comparison_id is not None:
                raw_by_id.setdefault(str(comparison_id), []).append(row)
        reviews: list[dict[str, Any]] = []
        for comparison in _records(metrics.get("comparisons")):
            comparison_id = comparison.get("comparison_id")
            raw_rows = raw_by_id.get(str(comparison_id), []) if comparison_id is not None else []
            changed = sorted({str(row.get("changed_element")) for row in raw_rows if row.get("changed_element")})
            held = sorted({str(row.get("held_fixed")) for row in raw_rows if row.get("held_fixed")})
            reviews.append(
                {
                    "comparison_id": comparison_id,
                    "status": comparison.get("status"),
                    "comparison_supported": comparison.get("comparison_supported") is True,
                    "random_assignment_established": comparison.get("random_assignment_established") is True,
                    "held_fixed_conditions_established": comparison.get("held_fixed_conditions_established") is True,
                    "assignment_methods": sorted({
                        str(row.get("assignment_method"))
                        for row in raw_rows
                        if row.get("assignment_method")
                    }) or comparison.get("assignment_methods", []),
                    "changed_elements": changed or comparison.get("changed_elements", []),
                    "held_fixed": held or comparison.get("held_fixed", []),
                    "claim_scope": comparison.get("claim_scope"),
                    "arm_results": comparison.get("arm_results", []),
                    "evidence_ids": {
                        "comparison_ids": [str(comparison_id)] if comparison_id is not None else [],
                        "delivery_ids": _strings(comparison.get("source_delivery_ids")),
                        "arm_ids": _strings(comparison.get("source_arm_ids")),
                        "report_ids": CreativeEngine._comparison_report_ids(comparison),
                    },
                    "interpretation": (
                        "Use the comparison only for the randomized bundle and recorded arms."
                        if comparison.get("comparison_supported") is True
                        else "Assignment or held-fixed evidence is insufficient for a causal element-level claim."
                    ),
                }
            )
        return reviews

    def _recommendations(
        self,
        *,
        evidence: dict[str, Any],
        metrics: dict[str, Any],
        request: dict[str, Any],
        client_ads: list[dict[str, Any]],
        client_by_id: dict[str, dict[str, Any]],
        delivery_by_id: dict[str, dict[str, Any]],
        segments: list[dict[str, Any]],
        comparison_reviews: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        recs: list[dict[str, Any]] = []
        supports: list[dict[str, Any]] = []
        blocked: list[dict[str, Any]] = []
        question = str(request.get("question") or "")
        lowered = question.casefold()
        objective = str(request.get("objective") or "primary metric")
        secondary = str(request.get("secondary_metric") or "secondary limit")

        # Explicit opening-shot requests can use segment engagement to choose a
        # test interval, but never to claim order or campaign-level performance.
        if "opening" in lowered and re.search(r"\b(?:test|recommend|edit)\b", lowered):
            eligible_segments = [
                row for row in segments
                if _number(row.get("segment_start_ms")) is not None
                and _number(row.get("segment_start_ms")) > 0
                and _number(row.get("playbacks_at_start")) is not None
                and _number(row.get("playbacks_at_start")) > 0
                and _number(row.get("cta_clicks")) is not None
            ]
            if eligible_segments:
                chosen = sorted(
                    eligible_segments,
                    key=lambda row: (
                        -float(row.get("cta_click_rate_per_100_starts") or 0),
                        str(row.get("ad_id")),
                        str(row.get("segment_report_id")),
                    ),
                )[0]
                ad_id = str(chosen["ad_id"])
                element = "video opening"
                fixed = self._element_held_fixed(element, ad_id, evidence, delivery_by_id)
                if fixed:
                    blocked.append({"ad_id": ad_id, "element": element, "reason": "This element is recorded as held fixed in a linked comparison.", "source_ids": fixed})
                else:
                    reference = f"{_timestamp(chosen.get('segment_start_ms'))}–{_timestamp(chosen.get('segment_end_ms'))}"
                    recs.append({
                        "ad_variant_id": ad_id,
                        "element": element,
                        "proposed_change": (
                            "Test moving the cited later video interval to the opening while keeping copy, CTA, offer, "
                            "audience, and placement fixed. Judge it on settled "
                            f"{objective} and {secondary}; segment CTA clicks are an engagement signal, not qualifying outcomes."
                        ),
                        "reference": reference,
                    })
                    supports.append(self._support_record(
                        rec_index=len(recs)-1,
                        explanation=self._video_test_explanation(ad_id, chosen, comparison_reviews, delivery_by_id),
                        source_ids=[
                            ad_id,
                            str(chosen.get("delivery_id")),
                            str(chosen.get("segment_report_id")),
                            *self._linked_comparison_ids(ad_id, comparison_reviews, delivery_by_id),
                        ],
                        delivery_ids=[str(chosen.get("delivery_id"))],
                        comparison_delivery_ids=self._linked_comparison_delivery_ids(ad_id, comparison_reviews, delivery_by_id),
                        report_ids=[
                            str(chosen.get("segment_report_id")),
                            *self._linked_comparison_report_ids(ad_id, comparison_reviews, delivery_by_id),
                        ],
                        comparison_ids=self._linked_comparison_ids(ad_id, comparison_reviews, delivery_by_id),
                        arm_ids=self._linked_comparison_arm_ids(ad_id, comparison_reviews, delivery_by_id),
                        media_paths=list(chosen.get("media_paths") or []),
                    ))

        # A multi-factor image comparison supports a follow-up that isolates one
        # image factor, not attribution to one of the factors already bundled.
        if not recs and "isolate" in lowered and comparison_reviews:
            for review in comparison_reviews:
                if review.get("comparison_supported") is not True or review.get("status") != "analyzed":
                    continue
                changed_text = " ".join(review.get("changed_elements") or []).casefold()
                if not re.search(r"\b(?:image|visual|picture|photo|cup|composition|framing)\b", changed_text):
                    continue
                if not re.search(r"\b(?:and|both)\b", changed_text):
                    continue
                selected_ad = self._best_confirmed_arm_ad(review, objective)
                if selected_ad is None:
                    continue
                ad_id = selected_ad
                element = "product image composition"
                fixed = self._element_held_fixed(element, ad_id, evidence, delivery_by_id)
                if fixed:
                    blocked.append({"ad_id": ad_id, "element": element, "reason": "This element is recorded as held fixed in a linked comparison.", "source_ids": fixed})
                    continue
                recs.append({
                    "ad_variant_id": ad_id,
                    "element": element,
                    "proposed_change": (
                        "Run a follow-up varying one recorded image factor at a time; hold the other image factor and the "
                        "comparison's fixed caption, audience, and placement constant. Judge the settled primary metric and secondary limit."
                    ),
                })
                supports.append(self._support_record(
                    rec_index=len(recs)-1,
                    explanation="The completed comparison changed more than one image feature. Its arm result is bundle-level; this follow-up isolates an image factor and does not claim which factor caused the recorded difference.",
                    source_ids=[ad_id, str(review.get("comparison_id")), *review["evidence_ids"]["delivery_ids"], *review["evidence_ids"]["arm_ids"]],
                    delivery_ids=[],
                    comparison_delivery_ids=review["evidence_ids"]["delivery_ids"],
                    report_ids=self._comparison_report_ids(review),
                    comparison_ids=[str(review.get("comparison_id"))] if review.get("comparison_id") is not None else [],
                    arm_ids=review["evidence_ids"]["arm_ids"],
                    media_paths=self._media_paths(client_by_id.get(ad_id, {}).get("media_path")),
                ))
                break

        # Explicit copy/message tests can be proposed from catalog copy and the
        # request wording. New copy is not invented; the client can supply it.
        copy_requested = bool(re.search(r"\b(?:copy|sentence|message|wording|caption)\b", lowered))
        if not recs and copy_requested and re.search(r"\b(?:test\w*|propos\w*|draft\w*|recommend\w*)\b", lowered):
            chosen_ad = self._most_relevant_ad(client_ads, request, metrics, delivery_by_id)
            if chosen_ad is not None:
                ad_id = str(chosen_ad["ad_id"])
                element = "ad copy"
                fixed = self._element_held_fixed(element, ad_id, evidence, delivery_by_id)
                if fixed:
                    blocked.append({"ad_id": ad_id, "element": element, "reason": "Copy/caption is recorded as held fixed in a linked comparison.", "source_ids": fixed})
                else:
                    proposed = self._copy_test_text(lowered, objective, secondary)
                    reference = self._relevant_copy_sentence(str(chosen_ad.get("ad_copy") or ""), question)
                    rec = {"ad_variant_id": ad_id, "element": "ad copy", "proposed_change": proposed}
                    if reference:
                        rec["reference"] = reference
                    recs.append(rec)
                    placements = [
                        row for row in _records(metrics.get("placements"))
                        if str(row.get("ad_id")) == ad_id
                    ]
                    supports.append(self._support_record(
                        rec_index=len(recs)-1,
                        explanation="The request explicitly asks for a copy/message test. The proposed direction follows the request and catalog text; no new product claim or exact copy line is fabricated.",
                        source_ids=[ad_id, *[str(did) for p in placements for did in p.get("source_delivery_ids", [])]],
                        delivery_ids=[str(did) for p in placements for did in p.get("source_delivery_ids", [])],
                        report_ids=[str(rid) for p in placements for rid in ((p.get("primary") or {}).get("source_report_ids", []) + (p.get("secondary") or {}).get("source_report_ids", []))],
                        media_paths=self._media_paths(chosen_ad.get("media_path")),
                    ))

        return recs, supports, blocked

    @staticmethod
    def _copy_test_text(question: str, objective: str, secondary: str) -> str:
        if "deliver" in question or "shipping" in question:
            direction = "states only a delivery promise the client can fulfill"
        elif re.search(r"\b(?:verify|verification|verified|check)\b", question):
            direction = "names the exact verification action requested"
        elif re.search(r"\b(?:starter test|tests|developer)\b", question):
            direction = "makes clear when the requested user action should happen"
        else:
            direction = "makes the requested user action explicit"
        return (
            f"Test one copy revision that {direction}; keep the CTA, offer, audience, and placement fixed. "
            f"Switch only if settled {objective} improves while {secondary} remains within its limit."
        )

    @staticmethod
    def _relevant_copy_sentence(copy_text: str, question: str) -> str | None:
        sentences = _sentences(copy_text)
        if not sentences:
            return None
        query = _word_tokens(question)
        lowered = question.casefold()
        focus_terms: set[str] = set()
        if re.search(r"\b(?:verify|verification|verified)\b", lowered):
            focus_terms.update({"verify", "verification", "verified", "check", "result", "expected", "output"})
        elif re.search(r"\b(?:starter tests?|developer)\b", lowered):
            focus_terms.update({"test", "tests", "starter", "review", "assigned"})
        elif re.search(r"\b(?:deliver|delivery|shipping)\b", lowered):
            focus_terms.update({"deliver", "delivery", "delivered", "shipping", "order", "offer"})
        ranked = sorted(
            sentences,
            key=lambda sentence: (
                -len(_word_tokens(sentence) & focus_terms),
                -len(_word_tokens(sentence) & query),
                sentences.index(sentence),
            ),
        )
        return ranked[0] if (_word_tokens(ranked[0]) & (query | focus_terms)) else None

    @staticmethod
    def _most_relevant_ad(
        ads: list[dict[str, Any]],
        request: dict[str, Any],
        metrics: dict[str, Any],
        delivery_by_id: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        query = _word_tokens(" ".join(str(request.get(key) or "") for key in ("question", "success_event")))
        supported_ad_ids = {
            str(placement.get("ad_id"))
            for placement in _records(metrics.get("placements"))
            if (placement.get("primary") or {}).get("status") == "confirmed"
        }
        delivered_ad_ids = {
            str(delivery.get("ad_id"))
            for delivery in delivery_by_id.values()
            if delivery.get("ad_id") is not None
        }
        candidates = [
            ad for ad in ads
            if str(ad.get("ad_id")) in delivered_ad_ids
            and str(ad.get("ad_copy") or "").strip()
        ]
        # An explicitly requested test may target an undelivered catalog ad.
        # In that case the recommendation is a measurement proposal, not a
        # performance-backed claim; source deliveries remain empty in support.
        if not candidates:
            candidates = [ad for ad in ads if str(ad.get("ad_copy") or "").strip()]
        if not candidates:
            return None
        return sorted(
            candidates,
            key=lambda ad: (
                -len(query & _word_tokens(str(ad.get("ad_copy") or ""))),
                -(str(ad.get("ad_id")) in supported_ad_ids),
                str(ad.get("ad_id")),
            ),
        )[0]

    @staticmethod
    def _element_held_fixed(
        element: str,
        ad_id: str,
        evidence: dict[str, Any],
        delivery_by_id: dict[str, dict[str, Any]],
    ) -> list[str]:
        connected_ids = {
            str(delivery_id)
            for delivery_id, delivery in delivery_by_id.items()
            if str(delivery.get("ad_id")) == ad_id
        }
        fields = {
            "ad copy": ("copy", "caption", "text", "wording"),
            "video opening": ("opening", "first scene", "opening shot"),
            "product image composition": ("image", "visual", "photo", "picture", "composition", "framing"),
        }
        terms = fields.get(element, (element.casefold(),))
        source_ids: set[str] = set()
        for test in _records(evidence.get("ab_tests")):
            if str(test.get("delivery_id")) not in connected_ids:
                continue
            held = str(test.get("held_fixed") or "").casefold()
            if any(re.search(rf"\b{re.escape(term)}\b", held) for term in terms):
                if test.get("comparison_id") is not None:
                    source_ids.add(str(test["comparison_id"]))
        return sorted(source_ids)

    @staticmethod
    def _best_confirmed_arm_ad(review: dict[str, Any], objective: str) -> str | None:
        placements = [
            placement
            for arm in review.get("arm_results", [])
            for placement in _records(arm.get("placement_metrics"))
            if placement.get("primary", {}).get("status") == "confirmed"
            and placement.get("secondary", {}).get("status") == "confirmed"
            and placement.get("secondary", {}).get("meets_limit") is True
        ]
        if not placements:
            return None
        def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
            primary = row.get("primary") or {}
            value = _number(primary.get("value"))
            if value is None:
                value = math.inf if objective == "cost_per_outcome" else -math.inf
            direction = value if objective == "cost_per_outcome" else -value
            return (direction, str(row.get("ad_id")), str(row.get("scope_id")))
        return str(sorted(placements, key=sort_key)[0].get("ad_id"))

    @staticmethod
    def _comparison_report_ids(review: dict[str, Any]) -> list[str]:
        report_ids: set[str] = set()
        for arm in review.get("arm_results", []):
            for placement in arm.get("placement_metrics", []):
                for metric_name in ("primary", "secondary"):
                    report_ids.update(_strings((placement.get(metric_name) or {}).get("source_report_ids")))
        return sorted(report_ids)

    @classmethod
    def _linked_comparison_reviews(
        cls,
        ad_id: str,
        reviews: list[dict[str, Any]],
        delivery_by_id: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return [
            review for review in reviews
            if any(
                str(delivery_by_id.get(str(delivery_id), {}).get("ad_id")) == ad_id
                for delivery_id in (review.get("evidence_ids") or {}).get("delivery_ids", [])
            )
        ]

    @classmethod
    def _linked_comparison_ids(
        cls, ad_id: str, reviews: list[dict[str, Any]], delivery_by_id: dict[str, dict[str, Any]]
    ) -> list[str]:
        return sorted({
            str(review["comparison_id"])
            for review in cls._linked_comparison_reviews(ad_id, reviews, delivery_by_id)
            if review.get("comparison_id") is not None
        })

    @classmethod
    def _linked_comparison_delivery_ids(
        cls, ad_id: str, reviews: list[dict[str, Any]], delivery_by_id: dict[str, dict[str, Any]]
    ) -> list[str]:
        return sorted({
            str(delivery_id)
            for review in cls._linked_comparison_reviews(ad_id, reviews, delivery_by_id)
            for delivery_id in (review.get("evidence_ids") or {}).get("delivery_ids", [])
        })

    @classmethod
    def _linked_comparison_arm_ids(
        cls, ad_id: str, reviews: list[dict[str, Any]], delivery_by_id: dict[str, dict[str, Any]]
    ) -> list[str]:
        return sorted({
            str(arm_id)
            for review in cls._linked_comparison_reviews(ad_id, reviews, delivery_by_id)
            for arm_id in (review.get("evidence_ids") or {}).get("arm_ids", [])
        })

    @classmethod
    def _linked_comparison_report_ids(
        cls, ad_id: str, reviews: list[dict[str, Any]], delivery_by_id: dict[str, dict[str, Any]]
    ) -> list[str]:
        return sorted({
            report_id
            for review in cls._linked_comparison_reviews(ad_id, reviews, delivery_by_id)
            for report_id in cls._comparison_report_ids(review)
        })

    @classmethod
    def _video_test_explanation(
        cls,
        ad_id: str,
        segment: dict[str, Any],
        reviews: list[dict[str, Any]],
        delivery_by_id: dict[str, dict[str, Any]],
    ) -> str:
        explanation = (
            "The linked segment has the strongest CTA-clicks-per-start rate among eligible later intervals in this case; "
            "this supports a test hypothesis only."
        )
        linked = cls._linked_comparison_reviews(ad_id, reviews, delivery_by_id)
        if linked:
            scopes = sorted({str(item.get("claim_scope")) for item in linked if item.get("claim_scope")})
            explanation += " A linked comparison informs context at " + "; ".join(scopes) + ", not this specific opening edit."
        return explanation

    @staticmethod
    def _support_record(
        *,
        rec_index: int,
        explanation: str,
        source_ids: list[str],
        delivery_ids: list[str],
        report_ids: list[str],
        media_paths: list[str],
        comparison_ids: list[str] | None = None,
        arm_ids: list[str] | None = None,
        comparison_delivery_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "recommendation_index": rec_index,
            "interpretation": "test_hypothesis",
            "explanation": explanation,
            "evidence_ids": {
                "source_ids": sorted(set(source_ids)),
                "delivery_ids": sorted(set(delivery_ids)),
                "report_ids": sorted(set(report_ids)),
                "comparison_ids": sorted(set(comparison_ids or [])),
                "arm_ids": sorted(set(arm_ids or [])),
                "comparison_delivery_ids": sorted(set(comparison_delivery_ids or [])),
                "media_paths": sorted(set(media_paths)),
            },
        }

    @staticmethod
    def _unique_evidence_refs(supports: list[dict[str, Any]]) -> list[dict[str, str]]:
        refs: dict[str, str] = {}
        for support in supports:
            ids = support.get("evidence_ids") or {}
            for source_id in ids.get("delivery_ids", []):
                refs.setdefault(str(source_id), "Delivery record links the creative variant to the observed placement.")
            for source_id in ids.get("comparison_delivery_ids", []):
                refs.setdefault(str(source_id), "Delivery record is one of the comparison's recorded arms.")
            for source_id in ids.get("report_ids", []):
                refs.setdefault(str(source_id), "Report supports the segment or performance evidence used for the proposed test.")
            for source_id in ids.get("comparison_ids", []):
                refs.setdefault(str(source_id), "A/B comparison supports only its recorded randomized arm bundle.")
            for source_id in ids.get("arm_ids", []):
                refs.setdefault(str(source_id), "Comparison arm defines one of the recorded variants.")
            for source_id in ids.get("source_ids", []):
                refs.setdefault(str(source_id), support.get("explanation", "Supports creative test hypothesis."))
        return [{"source_id": source_id, "detail": detail} for source_id, detail in sorted(refs.items())]

    @staticmethod
    def _peer_benchmarks(ads: list[dict[str, Any]], request: dict[str, Any]) -> list[dict[str, Any]]:
        question = str(request.get("question") or "").casefold()
        if not re.search(r"\b(?:peer|competitor|similar company|benchmark)\b", question):
            return []
        return [
            {
                "ad_id": ad.get("ad_id"),
                "brand": ad.get("brand"),
                "ad_source": ad.get("ad_source"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": ad.get("media_path"),
                "use_limit": "creative inspiration only; peer performance is not used to rank client ads",
            }
            for ad in ads
            if str(ad.get("ad_source") or "").casefold() in {"peer", "competitor", "peer_brand", "competitor_ad"}
        ]

