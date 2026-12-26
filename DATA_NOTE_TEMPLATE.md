# Day 3 Data Note (Template — Lock Before End of Day 3)

## 1. Sources & Licences
- **Platform / API:** YouTube Data API v3 (`search.list`, `channels.list`, `playlistItems.list`, `videos.list`)
- **Compliance:** Official Google API key access; zero HTML scraping. In accordance with YouTube API Terms and EnCode rules, raw bulk YouTube API dumps are not redistributed publicly; `scripts/fetch_youtube.py` + channel manifest + saved predictions are provided for reproducibility.
- **Single Result Metric:** `views` (`statistics.viewCount`)

## 2. Dataset Size & Rate-Card Coverage
- **Collection Date (UTC):** `<FILL_FROM_manifest>`
- **Total Creators:** `<FILL>` (minimum required: 300)
- **Total Posts:** `<FILL>` (minimum ≥40 posts/creator, covering ≥12 months)
- **Price Bands Covered:** `<FILL_BAND_COUNTS>` (minimum 3 of 5)

## 3. Split Dates & Random Seed (Immutable After Day 3)
- **Random Seed:** `2027`
- **Single-Snapshot Offset:** `end_date = collection_date_floor_utc - 30 days`
- **Final Test (8 weeks):** `[<final_test_start>, <end_date>)`
- **Tuning (8 weeks):** `[<tuning_start>, <final_test_start>)`
- **Training:** `< <tuning_start>`
- **Prior Result Lag:** `published_at <= prediction_date - 7 days`
- **Unseen Creators (10% random holdout):** `<LIST_OR_FILE_HASH>`

## 4. Known Gaps & Limitations
- Public API provides a single snapshot of `subscriberCount` and `viewCount` at collection time (hence 30-day end buffer and 7-day result lag).
- Public API does not provide audience demographics (age/gender/location); explanations strictly avoid demographic claims.
- Shorts vs. long-form durations differ structurally and are handled via pre-publish `duration_sec` features.
- *Past posts suggest what may work; they do not prove what will.*
