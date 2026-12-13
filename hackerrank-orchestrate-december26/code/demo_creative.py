"""Print copy, media, segment, comparison, and recommendation summaries."""

from __future__ import annotations

import json
import sys
from typing import Any

from creative import CreativeEngine


def _show_case(engine: CreativeEngine, case_id: str) -> None:
    result = engine.get_case_creative(case_id, sample=True)
    print(f"\n=== {case_id} ===")
    if result is None:
        print("No sample request was found.")
        return

    print(f"Campaign: {result['campaign_id']} | as_of: {result['as_of']}")
    print(f"Visual analysis: {result['visual_analysis']['status']} — {result['visual_analysis']['note']}")
    print("Client campaign ads:")
    for ad in result["ads"]:
        print(f"  {ad['ad_id']} | brand={ad['brand']} | CTA={ad['cta']!r}")
        print(f"    Copy: {ad['ad_copy']}")
        copy = ad["copy_analysis"]
        print(
            f"    Copy signals: {copy['facts']['word_count']} words, "
            f"{copy['facts']['sentence_count']} sentence(s); CTA check={copy['cta_relevance']['status']}"
        )
        if not ad["media"]:
            print("    Media: no catalog path.")
        for media in ad["media"]:
            detail = f"{media['media_type']} {media['status']}"
            if media.get("width") and media.get("height"):
                detail += f", {media['width']}x{media['height']}"
            if media.get("duration_seconds") is not None:
                detail += f", {media['duration_seconds']} sec at {media.get('fps')} fps"
            print(f"    Media: {media['media_path']} ({detail})")
    if result["excluded_ads"]:
        print("Excluded peer/noncampaign ads:", ", ".join(str(row["ad_id"]) for row in result["excluded_ads"]))
    if result["peer_benchmarks"]:
        print("Peer copy shown as inspiration only:")
        for peer in result["peer_benchmarks"]:
            print(f"  {peer['brand']} {peer['ad_id']}: {peer['ad_copy']}")

    print(f"Video segment records: {len(result['video_segments'])}; frames extracted: {len(result['video_frames'])}")
    ranked_segments = sorted(
        (row for row in result["video_segments"] if row.get("cta_click_rate_per_100_starts") is not None),
        key=lambda row: (-row["cta_click_rate_per_100_starts"], str(row.get("segment_report_id"))),
    )[:3]
    for segment in ranked_segments:
        start = segment.get("segment_start_ms")
        end = segment.get("segment_end_ms")
        print(
            f"  {segment['segment_report_id']} ad={segment['ad_id']} delivery={segment['delivery_id']} "
            f"{start}-{end} ms: {segment['cta_clicks']} CTA clicks / {segment['playbacks_at_start']} starts "
            f"({segment['cta_click_rate_per_100_starts']} per 100 starts)"
        )
    if result["video_segments"]:
        print("  Segment engagement is not treated as overall campaign performance.")

    for comparison in result["comparisons"]:
        print(
            f"Comparison {comparison['comparison_id']}: status={comparison['status']}, "
            f"supported={comparison['comparison_supported']}, scope={comparison.get('claim_scope')}"
        )
        print(f"  Changed elements: {comparison['changed_elements']}")
        print(f"  Held fixed: {comparison['held_fixed']}")

    print("Creative recommendations (published JSON fields):")
    if not result["creative_recommendations"]:
        print("  None; the request/evidence did not support an additional creative test.")
    else:
        print(json.dumps(result["creative_recommendations"], ensure_ascii=False, indent=2))
    for support in result["recommendation_support"]:
        print(f"  Support: {support['explanation']}")
        print(f"  Evidence IDs/media paths: {support['evidence_ids']}")
    for blocked in result["blocked_recommendations"]:
        print(f"  Blocked edit: {blocked['element']} for {blocked['ad_id']} — {blocked['reason']}")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    with CreativeEngine() as engine:
        for case_id in ("case_01", "case_03", "case_12"):
            _show_case(engine, case_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

