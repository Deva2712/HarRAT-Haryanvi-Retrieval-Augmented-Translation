"""Step 1 of plan Section 5: register STAGE Haryanvi productions (public catalogue pages only).

Reads public pages allowed by robots.txt, one request every 2 s. Downloads no media or subtitles.
Output: data/inventory/production_inventory.csv (one row per production).
"""
import csv, json, re, time, urllib.request
from datetime import date
from pathlib import Path

BASE = "https://www.stage.in"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) HarRAT-research-catalogue/0.1"
OUT = Path(__file__).resolve().parent.parent / "data/inventory/production_inventory.csv"
FIELDS = ["production_id", "title", "type", "catalogue_url", "episode_count", "episode_runtime_sum_min",
          "platform_language_tag", "subtitle_track_visible", "original_language", "permission_status",
          "registered_on", "notes"]


def get(path):
    req = urllib.request.Request(BASE + path, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "ignore").replace('\\"', '"')
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def parse(html, slug):
    first = lambda pat: (m.group(1) if (m := re.search(pat, html)) else "")
    # Episode durations (seconds) appear once per episode object; dedupe by episode id.
    eps = {eid: int(d) for d, eid in re.findall(
        r'"duration":(\d+),"episodeOrder":\d+,"freeEpisode":\w+,"genreList":\[[^\]]*\],"id":(\d+)', html)}
    langs = sorted(set(re.findall(r'"language":"([a-z]+)"', html)))
    caption_keys = set(re.findall(r'"(subtitleList|subtitles|captions|textTracks|ccList)"\s*:', html))
    return {
        "title": (first(r'"title":"([^"]+)","totalEpisodes"') or first(r"<title>([^<|]+)"))
                 .split(" - Stream Movie Online")[0].strip(),
        "episode_count": first(r'"totalEpisodes":(\d+)') or ("1" if "/movie/" in slug else ""),
        "episode_runtime_sum_min": round(sum(eps.values()) / 60) if eps else "",
        "platform_language_tag": ",".join(langs),
        "subtitle_track_visible": "yes" if caption_keys else "not visible on public page",
    }


def main():
    links = sorted(set(re.findall(r'/en/haryanvi/(?:show|movie|microdrama)/[a-z0-9-]+-\d+', get("/en/haryanvi"))))
    rows = []
    for i, path in enumerate(links, 1):
        time.sleep(2)
        row = {"production_id": f"prod{i:02d}", "type": path.split("/")[3], "catalogue_url": BASE + path,
               "original_language": "unknown", "permission_status": "not requested",
               "registered_on": date.today().isoformat(), "notes": ""}
        try:
            row.update(parse(get(path), path))
        except OSError as e:
            row["notes"] = f"fetch failed: {e}"
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} productions -> {OUT}")


if __name__ == "__main__":
    main()
