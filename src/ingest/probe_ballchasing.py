"""One-off probe: check the ballchasing API works with your key and save sample responses.

Run from the project root:
    python -m src.ingest.probe_ballchasing

Saves raw JSON to data/raw/_probe/ballchasing/ and prints the structure (field names and
types), never your API key.
"""
import json
import os
import time
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "_probe" / "ballchasing"

# A real 2024 EU Open Qualifier series group, taken from its Liquipedia match (KC vs Suhhh).
SAMPLE_GROUP_ID = "kc-vs-suh-cynh89n27a"


def describe(value, indent=0, max_list_items=1):
    """Print field names and types of a JSON value, recursing into dicts and the first list item."""
    pad = "  " * indent
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, (dict, list)):
                print(f"{pad}{key}: {type(child).__name__}")
                describe(child, indent + 1, max_list_items)
            else:
                print(f"{pad}{key}: {type(child).__name__} = {str(child)[:60]!r}")
    elif isinstance(value, list):
        print(f"{pad}[{len(value)} items]")
        for item in value[:max_list_items]:
            describe(item, indent + 1, max_list_items)


def main():
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("BALLCHASING_API_KEY")
    if not api_key:
        raise SystemExit("BALLCHASING_API_KEY is missing. Copy .env.example to .env and add your key.")

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text())
    bc = config["sources"]["ballchasing"]
    session = requests.Session()
    session.headers["Authorization"] = api_key
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def get(name, path, params=None):
        time.sleep(bc["seconds_between_requests"])
        response = session.get(bc["api_url"] + path, params=params, timeout=30)
        print(f"\n===== {name}: GET {path} {params or ''} -> HTTP {response.status_code}")
        if response.status_code != 200:
            print(response.text[:500])
            return None
        data = response.json()
        (OUT_DIR / f"{name}.json").write_text(json.dumps(data, indent=2))
        return data

    ping = get("ping", "/")
    if ping is None:
        raise SystemExit("Key rejected or API down. Stopping.")
    print("account type:", ping.get("type"), "| name:", ping.get("name"))

    replays = get("replays_by_uploader", "/replays",
                  {"uploader": bc["rlcs_uploader_id"], "count": 2, "sort-by": "replay-date"})
    if replays and replays.get("list"):
        print("uploader name on newest replay:", replays["list"][0].get("uploader", {}).get("name"))
        describe(replays)
        replay = get("replay_detail", f"/replays/{replays['list'][0]['id']}")
        if replay:
            describe(replay)

    groups = get("groups_by_creator", "/groups", {"creator": bc["rlcs_uploader_id"], "count": 5})
    if groups:
        describe(groups, max_list_items=5)

    group = get("sample_group", f"/groups/{SAMPLE_GROUP_ID}")
    if group:
        describe(group)
        group_replays = get("sample_group_replays", "/replays", {"group": SAMPLE_GROUP_ID, "count": 10})
        if group_replays:
            for r in group_replays.get("list", []):
                print(r.get("date"), r.get("replay_title"), r.get("map_name"),
                      r.get("blue", {}).get("name"), r.get("blue", {}).get("goals"), "-",
                      r.get("orange", {}).get("goals"), r.get("orange", {}).get("name"),
                      "OT" if r.get("overtime") else "")


if __name__ == "__main__":
    main()
