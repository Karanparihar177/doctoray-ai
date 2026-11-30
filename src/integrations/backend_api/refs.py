"""Pull video locations out of whatever shape the backend's "videos" endpoint returns."""
from __future__ import annotations

REF_KEYS = ("url", "signedUrl", "signed_url", "presignedUrl", "presigned_url", "path", "key", "s3Key", "s3_key",
            "videoPath", "video_path", "videoUrl", "video_url", "location")
WRAPPER_KEYS = ("data", "videos", "result", "results", "items")
ORDER_KEYS = ("createdAt", "created_at", "startedAt", "started_at", "order")


def extract_refs(data) -> list[str]:
    """Video locations in the backend's order (or by createdAt)."""
    if isinstance(data, dict):
        for key in WRAPPER_KEYS:
            if key in data:
                return extract_refs(data[key])
        data = [data]
    if isinstance(data, str):
        data = [data]
    items = []
    for i, item in enumerate(data or []):
        ref, order = None, ""
        if isinstance(item, str):
            ref = item
        elif isinstance(item, dict):
            ref = next((item[k] for k in REF_KEYS if isinstance(item.get(k), str) and item[k]), None)
            order = str(next((item[k] for k in ORDER_KEYS if item.get(k) is not None), ""))
        if ref:
            items.append((order, i, ref.strip()))
    items.sort(key=lambda t: (t[0], t[1]))
    return [ref for _, _, ref in items]
