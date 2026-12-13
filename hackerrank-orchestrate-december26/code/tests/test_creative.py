from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative import CreativeEngine


def _evidence(
    *,
    ads: list[dict[str, Any]] | None = None,
    deliveries: list[dict[str, Any]] | None = None,
    segments: list[dict[str, Any]] | None = None,
    ab_tests: list[dict[str, Any]] | None = None,
    question: str = "",
    campaign_id: str = "campaign_test",
) -> dict[str, Any]:
    return {
        "case_id": "creative_case",
        "as_of": "2026-01-10",
        "request": {
            "case_id": "creative_case",
            "campaign_id": campaign_id,
            "as_of": "2026-01-10",
            "question": question,
            "objective": "cost_per_outcome",
            "success_event": "first_paid_order",
            "secondary_metric": "refund_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 10,
        },
        "campaign_brief": {"source_id": "brief_test", "text": "Campaign brief."},
        "ads": ads or [
            {
                "ad_id": "ad_client",
                "campaign_id": campaign_id,
                "ad_source": "campaign",
                "brand": "Example",
                "ad_copy": "Order the featured product today.",
                "cta": "Shop Now",
                "media_path": "",
            }
        ],
        "deliveries": deliveries or [],
        "video_segment_metrics": segments or [],
        "ab_tests": ab_tests or [],
        "evidence_ids": {"ad_ids": ["ad_client"]},
    }


def _metrics(
    *,
    placements: list[dict[str, Any]] | None = None,
    comparisons: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {"placements": placements or [], "comparisons": comparisons or []}


def _make_image(path: Path, size: tuple[int, int] = (16, 8)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(20, 120, 220)).save(path, format="JPEG")


def test_image_metadata_extraction(tmp_path: Path) -> None:
    _make_image(tmp_path / "dataset" / "media" / "sample.jpg", (32, 16))
    ev = _evidence(ads=[{
        "ad_id": "ad_client", "campaign_id": "campaign_test", "ad_source": "campaign",
        "brand": "Example", "ad_copy": "Shop our product.", "cta": "Shop Now",
        "media_path": "media/sample.jpg",
    }])

    result = CreativeEngine(repo_root=tmp_path).analyze(ev, _metrics())
    media = result["ads"][0]["media"][0]

    assert media["status"] == "readable"
    assert media["media_type"] == "image"
    assert media["format"] == "JPEG"
    assert media["width"] == 32
    assert media["height"] == 16
    assert media["aspect_ratio"] == 2.0
    assert media["visual_analysis"]["status"] == "not_performed"
    assert result["ads"][0]["copy_analysis"]["facts"]["word_count"] == 3


def test_video_metadata_and_frame_extraction() -> None:
    engine = CreativeEngine(repo_root=REPO_ROOT)
    video = "media/starbucks/scheduled-pickup-1094349916323568.mp4"
    ev = _evidence(
        ads=[{
            "ad_id": "ad_client", "campaign_id": "campaign_test", "ad_source": "campaign",
            "brand": "Example", "ad_copy": "Order in the app.", "cta": "Install Now",
            "media_path": video,
        }],
        deliveries=[{"delivery_id": "delivery_video", "ad_id": "ad_client", "scope_id": "scope_a"}],
    )
    result = engine.analyze(ev, _metrics(), include_frame_data=True)

    media = result["ads"][0]["media"][0]
    frame = result["video_frames"][0]
    assert media["status"] == "readable"
    assert media["media_type"] == "video"
    assert media["duration_seconds"] > 0
    assert media["fps"] > 0
    assert frame["status"] == "extracted"
    assert frame["delivery_id"] == "delivery_video"
    assert frame["ad_id"] == "ad_client"
    assert frame["image_mime_type"] == "image/jpeg"
    assert frame["image_data_base64"]
    assert frame["visual_analysis"]["status"] == "not_performed"


def test_missing_and_unreadable_media_are_reported_without_crashing(tmp_path: Path) -> None:
    bad_path = tmp_path / "dataset" / "media" / "broken.jpg"
    bad_path.parent.mkdir(parents=True)
    bad_path.write_bytes(b"not an image")
    ads = [
        {"ad_id": "ad_missing", "campaign_id": "campaign_test", "ad_source": "campaign", "brand": "Example", "ad_copy": "", "cta": None, "media_path": "media/not-found.jpg"},
        {"ad_id": "ad_broken", "campaign_id": "campaign_test", "ad_source": "campaign", "brand": "Example", "ad_copy": "", "cta": None, "media_path": "media/broken.jpg"},
    ]
    result = CreativeEngine(repo_root=tmp_path).analyze(_evidence(ads=ads), _metrics())

    statuses = {ad["ad_id"]: ad["media"][0]["status"] for ad in result["ads"]}
    assert statuses == {"ad_missing": "missing", "ad_broken": "unreadable"}


def test_multiple_carousel_paths_are_split_and_inspected(tmp_path: Path) -> None:
    _make_image(tmp_path / "dataset" / "media" / "one.jpg")
    _make_image(tmp_path / "dataset" / "media" / "two.jpg", (10, 20))
    ad = {
        "ad_id": "ad_client", "campaign_id": "campaign_test", "ad_source": "campaign",
        "brand": "Example", "ad_copy": "See every product.", "cta": "Shop Now",
        "media_path": "media/one.jpg\nmedia/two.jpg",
    }
    result = CreativeEngine(repo_root=tmp_path).analyze(_evidence(ads=[ad]), _metrics())

    assert [row["media_path"] for row in result["ads"][0]["media"]] == ["media/one.jpg", "media/two.jpg"]
    assert [row["status"] for row in result["ads"][0]["media"]] == ["readable", "readable"]


def test_media_path_resolution_rejects_traversal_and_absolute_paths(tmp_path: Path) -> None:
    engine = CreativeEngine(repo_root=tmp_path)

    assert engine.resolve_media_path("media/image.jpg") == (tmp_path / "dataset" / "media" / "image.jpg").resolve()
    assert engine.resolve_media_path("../outside.jpg") is None
    assert engine.resolve_media_path("..\\..\\outside.jpg") is None
    assert engine.resolve_media_path("C:\\outside.jpg") is None
    assert engine.resolve_media_path("/outside.jpg") is None


def test_peer_ads_are_excluded_from_client_recommendations() -> None:
    ads = [
        {"ad_id": "ad_client", "campaign_id": "campaign_test", "ad_source": "campaign", "brand": "Example", "ad_copy": "Order this item.", "cta": "Shop Now", "media_path": ""},
        {"ad_id": "ad_peer", "campaign_id": "campaign_test", "ad_source": "peer", "brand": "Other Brand", "ad_copy": "Free delivery today.", "cta": "Shop Now", "media_path": "media/peer.jpg"},
    ]
    result = CreativeEngine().analyze(
        _evidence(ads=ads, question="Read the peer creative and propose a client copy test."), _metrics()
    )

    assert [ad["ad_id"] for ad in result["ads"]] == ["ad_client"]
    assert result["excluded_ads"][0]["ad_id"] == "ad_peer"
    assert result["peer_benchmarks"][0]["ad_id"] == "ad_peer"
    assert all(rec["ad_variant_id"] != "ad_peer" for rec in result["creative_recommendations"])


def test_video_segment_is_associated_with_delivery_ad_and_source_ids() -> None:
    with CreativeEngine() as engine:
        result = engine.get_case_creative("case_01", sample=True, include_frame_data=True)

    assert result is not None
    segment = next(row for row in result["video_segments"] if row["segment_report_id"] == "video-segment_02")
    frame = next(row for row in result["video_frames"] if row["segment_report_id"] == "video-segment_02")
    assert segment["ad_id"] == "ad_13"
    assert segment["delivery_id"] == "delivery_03"
    assert segment["cta_click_rate_per_100_starts"] == pytest.approx(36 / 690 * 100, abs=0.0001)
    assert frame["evidence_ids"]["ad_id"] == ["ad_13"]
    assert frame["evidence_ids"]["delivery_id"] == ["delivery_03"]
    assert frame["evidence_ids"]["video_segment_report_ids"] == ["video-segment_02"]
    support = result["recommendation_support"][0]["evidence_ids"]
    assert "ab-test_01" in support["comparison_ids"]
    assert {"arm_01", "arm_02"}.issubset(set(support["arm_ids"]))
    assert {"delivery_01", "delivery_02"}.issubset(set(support["comparison_delivery_ids"]))
    assert "outcome-report_02" in support["report_ids"]
    assert any(ref["source_id"] == "video-segment_02" for ref in result["evidence_refs"])
    assert any(ref["source_id"] == "ab-test_01" for ref in result["evidence_refs"])


def test_held_fixed_copy_cannot_be_recommended_for_edit() -> None:
    ad = {"ad_id": "ad_client", "campaign_id": "campaign_test", "ad_source": "campaign", "brand": "Example", "ad_copy": "Order the product now.", "cta": "Shop Now", "media_path": ""}
    metrics = _metrics(
        placements=[{
            "ad_id": "ad_client", "scope_id": "scope_a", "source_delivery_ids": ["delivery_a"],
            "primary": {"name": "cost_per_outcome", "value": 5, "status": "confirmed", "source_report_ids": ["report_primary"]},
            "secondary": {"name": "refund_rate", "status": "confirmed", "meets_limit": True, "source_report_ids": ["report_secondary"]},
        }]
    )
    evidence = _evidence(
        ads=[ad],
        deliveries=[{"delivery_id": "delivery_a", "ad_id": "ad_client", "scope_id": "scope_a"}],
        ab_tests=[{"comparison_id": "ab_fixed", "arm_id": "arm_a", "delivery_id": "delivery_a", "changed_element": "image format", "held_fixed": "Both arms held copy, CTA, offer and audience constant."}],
        question="Propose a copy sentence test.",
    )
    result = CreativeEngine().analyze(evidence, metrics)

    assert result["creative_recommendations"] == []
    assert result["blocked_recommendations"][0]["source_ids"] == ["ab_fixed"]


def test_confounded_ab_comparison_supports_only_isolating_follow_up() -> None:
    with CreativeEngine() as engine:
        result = engine.get_case_creative("case_32", sample=True)

    assert result is not None
    comparison = result["comparisons"][0]
    assert comparison["comparison_supported"] is True
    assert "randomized arm bundle" in comparison["claim_scope"]
    rec = result["creative_recommendations"][0]
    assert rec["element"] == "product image composition"
    assert "one recorded image factor at a time" in rec["proposed_change"]
    assert "caused" in result["recommendation_support"][0]["explanation"]
    assert "caption" in rec["proposed_change"] and "constant" in rec["proposed_change"]


def test_evidence_ids_and_published_recommendation_schema() -> None:
    with CreativeEngine() as engine:
        result = engine.get_case_creative("case_01", sample=True)

    assert result is not None
    assert len(result["creative_recommendations"]) == 1
    rec = result["creative_recommendations"][0]
    assert set(rec).issubset({"ad_variant_id", "element", "proposed_change", "reference"})
    assert {"ad_variant_id", "element", "proposed_change"}.issubset(rec)
    assert rec["ad_variant_id"] == "ad_13"
    support = result["recommendation_support"][0]["evidence_ids"]
    assert {"ad_13", "delivery_03", "video-segment_02"}.issubset(set(support["source_ids"]))
    assert {"ad_13", "delivery_03", "video-segment_02"}.issubset(
        {row["source_id"] for row in result["evidence_refs"]}
    )


def test_default_visual_analysis_makes_no_content_claims() -> None:
    with CreativeEngine() as engine:
        result = engine.get_case_creative("case_03", sample=True)

    assert result is not None
    assert result["visual_analysis"]["status"] == "metadata_only"
    assert all(ad["media"][0]["visual_analysis"]["status"] == "not_performed" for ad in result["ads"] if ad["media"] and ad["media"][0]["media_type"] == "image")
    assert not any("shows" in rec["proposed_change"].casefold() for rec in result["creative_recommendations"])


def test_copy_clarity_and_cta_analysis_is_labeled_as_heuristic() -> None:
    ev = _evidence()
    result = CreativeEngine().analyze(ev, _metrics())
    analysis = result["ads"][0]["copy_analysis"]

    assert analysis["status"] == "heuristic_only"
    assert analysis["facts"]["word_count"] == 5
    assert analysis["facts"]["sentence_count"] == 1
    assert analysis["cta_relevance"]["status"] == "heuristic_alignment_signal"
    assert "not a semantic" in analysis["cta_relevance"]["method"]


def test_configured_visual_observer_receives_image_bytes(tmp_path: Path) -> None:
    image_path = tmp_path / "dataset" / "media" / "observer.jpg"
    _make_image(image_path)
    seen: list[dict[str, Any]] = []

    def observer(content: bytes, context: dict[str, Any]) -> dict[str, Any]:
        seen.append({"length": len(content), "context": context})
        return {"objects": ["test observation"]}

    ad = {"ad_id": "ad_client", "campaign_id": "campaign_test", "ad_source": "campaign", "brand": "Example", "ad_copy": "Shop.", "cta": "Shop Now", "media_path": "media/observer.jpg"}
    result = CreativeEngine(repo_root=tmp_path, vision_observer=observer).analyze(_evidence(ads=[ad]), _metrics())

    assert len(seen) == 1 and seen[0]["length"] > 0
    assert result["ads"][0]["media"][0]["visual_analysis"] == {
        "status": "completed", "observations": {"objects": ["test observation"]}
    }

