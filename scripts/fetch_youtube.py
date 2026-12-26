"""Official YouTube Data API v3 collector (legal, quota-aware, resumable).

Uses:
  - search.list (100 units) ONLY for initial channel discovery across gaming/tech queries
  - channels.list (1 unit / 50 channels) for subscriber snapshot & uploads playlist ID
  - playlistItems.list (1 unit / 50 videos) to list recent ~24 months of uploads
  - videos.list (1 unit / 50 videos) for exact publishedAt, title/description/tags, duration, views

Outputs:
  - data/raw/creators.parquet
  - data/raw/posts.parquet
  - data/raw/collection_manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv

from spend_it_right.config import PROJECT_ROOT, RAW_DATA_DIR, get_rate_card_band

YT_BASE = "https://www.googleapis.com/youtube/v3"

# Curated gaming & tech review queries spanning mega to nano creator ecosystems
DEFAULT_DISCOVERY_QUERIES: tuple[str, ...] = (
    "budget gaming headset review",
    "gaming peripherals setup review",
    "budget mechanical keyboard review",
    "budget gaming mouse review",
    "pc build guide budget gpu",
    "laptop review gaming student",
    "valorant fps settings guide",
    "indie tech review unboxing",
    "gaming monitor review 144hz",
    "budget microphone streaming review",
    "steam deck handheld gaming review",
    "console gaming news review",
)

_DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")


def parse_iso8601_duration_sec(raw: str | None) -> int:
    """Convert YouTube ISO-8601 duration (e.g. PT12M34S) to integer seconds."""
    if not raw:
        return 0
    m = _DURATION_RE.match(raw)
    if not m:
        return 0
    hours = int(m.group(1) or 0)
    mins = int(m.group(2) or 0)
    secs = int(m.group(3) or 0)
    return hours * 3600 + mins * 60 + secs


class YouTubeCollector:
    """Resumable YouTube Data API v3 client with strict daily quota tracking."""

    def __init__(self, api_key: str, max_quota_units: int = 9_000) -> None:
        self.api_key = api_key
        self.max_quota_units = max_quota_units
        self.quota_used = 0
        self.client = httpx.Client(timeout=20.0)

    def _get(self, endpoint: str, params: dict[str, str | int], unit_cost: int) -> dict:
        if self.quota_used + unit_cost > self.max_quota_units:
            raise RuntimeError(
                f"Quota safety cap reached ({self.quota_used}/{self.max_quota_units} units used)."
            )
        merged = {**params, "key": self.api_key}
        resp = self.client.get(f"{YT_BASE}/{endpoint}", params=merged)
        self.quota_used += unit_cost
        if resp.status_code == 403 and "quotaExceeded" in resp.text:
            raise RuntimeError("YouTube Data API daily quota exceeded (HTTP 403).")
        resp.raise_for_status()
        return resp.json()

    def discover_channel_ids(
        self,
        queries: tuple[str, ...] = DEFAULT_DISCOVERY_QUERIES,
        pages_per_query: int = 2,
    ) -> list[str]:
        """Discover public channel IDs via search.list (100 units/call)."""
        seen: set[str] = set()
        for q in queries:
            page_token: str | None = None
            for _ in range(pages_per_query):
                params: dict[str, str | int] = {
                    "part": "snippet",
                    "type": "video",
                    "q": q,
                    "maxResults": 50,
                    "relevanceLanguage": "en",
                }
                if page_token:
                    params["pageToken"] = page_token
                data = self._get("search", params, unit_cost=100)
                for item in data.get("items", []):
                    cid = item.get("snippet", {}).get("channelId")
                    if cid:
                        seen.add(cid)
                page_token = data.get("nextPageToken")
                if not page_token:
                    break
        return sorted(seen)

    def fetch_channels(self, channel_ids: list[str]) -> list[dict]:
        """Fetch channel subscriber snapshot & uploads playlist (1 unit / 50 channels)."""
        rows: list[dict] = []
        for start in range(0, len(channel_ids), 50):
            batch = channel_ids[start : start + 50]
            data = self._get(
                "channels",
                {
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(batch),
                    "maxResults": 50,
                },
                unit_cost=1,
            )
            for item in data.get("items", []):
                stats = item.get("statistics", {})
                if stats.get("hiddenSubscriberCount"):
                    continue
                subs = int(stats.get("subscriberCount", 0))
                uploads = (
                    item.get("contentDetails", {})
                    .get("relatedPlaylists", {})
                    .get("uploads")
                )
                if not uploads:
                    continue
                band_name, price_inr = get_rate_card_band(subs)
                rows.append(
                    {
                        "creator_id": item["id"],
                        "creator_name": item.get("snippet", {}).get("title", item["id"]),
                        "follower_count": subs,
                        "band_name": band_name,
                        "price_per_post_inr": price_inr,
                        "uploads_playlist_id": uploads,
                        "channel_video_count": int(stats.get("videoCount", 0)),
                    }
                )
        return rows

    def fetch_channel_video_ids(
        self,
        uploads_playlist_id: str,
        cutoff_oldest: datetime,
        max_pages: int = 4,
    ) -> list[str]:
        """Fetch up to max_pages*50 recent upload video IDs back to cutoff_oldest."""
        video_ids: list[str] = []
        page_token: str | None = None
        for _ in range(max_pages):
            params: dict[str, str | int] = {
                "part": "contentDetails",
                "playlistId": uploads_playlist_id,
                "maxResults": 50,
            }
            if page_token:
                params["pageToken"] = page_token
            data = self._get("playlistItems", params, unit_cost=1)
            reached_cutoff = False
            for item in data.get("items", []):
                cd = item.get("contentDetails", {})
                vid = cd.get("videoId")
                pub_raw = cd.get("videoPublishedAt")
                if not vid or not pub_raw:
                    continue
                pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
                if pub_dt < cutoff_oldest:
                    reached_cutoff = True
                    continue
                video_ids.append(vid)
            page_token = data.get("nextPageToken")
            if reached_cutoff or not page_token:
                break
        return video_ids

    def fetch_video_details(self, video_ids: list[str]) -> list[dict]:
        """Fetch exact video stats & captions (1 unit / 50 videos)."""
        posts: list[dict] = []
        for start in range(0, len(video_ids), 50):
            batch = video_ids[start : start + 50]
            data = self._get(
                "videos",
                {
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(batch),
                    "maxResults": 50,
                },
                unit_cost=1,
            )
            for item in data.get("items", []):
                snippet = item.get("snippet", {})
                stats = item.get("statistics", {})
                cd = item.get("contentDetails", {})
                if "viewCount" not in stats:
                    continue
                posts.append(
                    {
                        "post_id": item["id"],
                        "creator_id": snippet.get("channelId"),
                        "published_at": snippet.get("publishedAt"),
                        "title": snippet.get("title", ""),
                        "description": (snippet.get("description") or "")[:600],
                        "tags": "|".join(snippet.get("tags") or []),
                        "duration_sec": parse_iso8601_duration_sec(cd.get("duration")),
                        "views": int(stats["viewCount"]),
                        "likes": int(stats.get("likeCount", 0)),
                        "comments": int(stats.get("commentCount", 0)),
                    }
                )
        return posts


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Collect legal creator/post history via YouTube Data API v3.")
    parser.add_argument("--max-quota", type=int, default=8_500)
    parser.add_argument("--months-back", type=int, default=20)
    parser.add_argument("--min-posts", type=int, default=40)
    parser.add_argument("--seed-file", type=Path, default=None, help="Optional txt file of channel IDs (one per line)")
    args = parser.parse_args()

    api_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "YOUTUBE_API_KEY is not set. Add it to .env (see .env.example) and re-run."
        )

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    collector = YouTubeCollector(api_key=api_key, max_quota_units=args.max_quota)
    collected_at = datetime.now(timezone.utc)
    cutoff_oldest = collected_at - timedelta(days=30 * args.months_back)

    if args.seed_file and args.seed_file.exists():
        channel_ids = [
            line.strip()
            for line in args.seed_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
    else:
        channel_ids = collector.discover_channel_ids()

    print(f"Discovered {len(channel_ids)} candidate channels (quota used: {collector.quota_used}).")
    channels = collector.fetch_channels(channel_ids)
    # Keep channels likely to satisfy >= 40 posts
    channels = [c for c in channels if c["channel_video_count"] >= args.min_posts]
    print(f"Filtered to {len(channels)} active channels with >= {args.min_posts} lifetime videos.")

    all_posts: list[dict] = []
    valid_creators: list[dict] = []
    for c in channels:
        try:
            vids = collector.fetch_channel_video_ids(
                c["uploads_playlist_id"], cutoff_oldest=cutoff_oldest, max_pages=4
            )
            if len(vids) < args.min_posts:
                continue
            details = collector.fetch_video_details(vids)
            if len(details) >= args.min_posts:
                valid_creators.append(c)
                all_posts.extend(details)
            time.sleep(0.05)
        except RuntimeError as exc:
            print(f"Stopping safely: {exc}")
            break

    creators_df = pd.DataFrame(valid_creators)
    posts_df = pd.DataFrame(all_posts)
    creators_df.to_parquet(RAW_DATA_DIR / "creators.parquet", index=False)
    posts_df.to_parquet(RAW_DATA_DIR / "posts.parquet", index=False)

    manifest = {
        "source": "YouTube Data API v3 (channels.list, playlistItems.list, videos.list, search.list)",
        "collection_date_utc": collected_at.isoformat(),
        "single_snapshot": True,
        "quota_used": collector.quota_used,
        "num_creators": len(creators_df),
        "num_posts": len(posts_df),
        "band_counts": creators_df["band_name"].value_counts().to_dict() if not creators_df.empty else {},
    }
    (RAW_DATA_DIR / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
