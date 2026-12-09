"""Team logos from Liquipedia, shown next to team names on the dashboard.

    python -m src.ingest.logos      # fetch logos for active teams that don't have one yet (run_all calls this)

For each team: expand Liquipedia's {{TeamIcon|team}} template (the square icon its own pages use, with a
light-mode and often a separate dark-mode file), ask for a small thumbnail of each file, download it once and
shrink it to a WebP icon in data/raw/liquipedia/logos/. data/raw is kept between runs (GitHub Actions cache),
so after the first run only new teams, and teams last checked over logos.recheck_days ago, cost requests.

Logos belong to the teams. Liquipedia hosts them as fair-use logos, not under its CC-BY-SA licence; the page
uses them only to label teams and says it is not affiliated with them. Requests follow Liquipedia's API terms
(the Liquipedia client's rate limits and User-Agent), and a rate limit stops the step: the page then simply
shows the logos it already has.
"""
from __future__ import annotations

import io
import json
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone

from src.common import get_logger, load_config, project_path
from src.ingest.http_client import RateLimited
from src.ingest.liquipedia import BATCH, Liquipedia

log = get_logger("logos")
FILE_LINK = re.compile(r"\[\[File:([^|\]]+)")
SEP = "\n@@\n"


def logo_dir():
    return project_path(load_config()["paths"]["raw_dir"]) / "liquipedia" / "logos"


def load_manifest() -> dict:
    """team_id -> {"light": file or None, "dark": file or None, "checked_at": iso}. Files are in logo_dir()."""
    path = logo_dir() / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def active_teams(cfg: dict) -> list[str]:
    """Teams the page shows prominently: current ratings (active teams) and upcoming matches."""
    db = project_path(cfg["paths"]["db"])
    teams = []
    with closing(sqlite3.connect(db)) as conn:
        for sql in ("SELECT team_id FROM pbi_team_ratings_current ORDER BY rank",
                    "SELECT team_a_id FROM upcoming_matches UNION SELECT team_b_id FROM upcoming_matches"):
            try:
                teams += [r[0] for r in conn.execute(sql) if r[0] and not r[0].startswith("bc:")]
            except sqlite3.OperationalError:     # table not built yet
                pass
    return list(dict.fromkeys(teams))


def icon_files(expanded: str) -> tuple[str | None, str | None]:
    """(light, dark) file names from one expanded {{TeamIcon}}: lightmode/darkmode spans, or one allmode file."""
    light = dark = None
    for span in re.findall(r'<span class="team-template-image-icon([^"]*)">(.*?)</span>', expanded, flags=re.S):
        classes, inner = span
        m = FILE_LINK.search(inner)
        if not m:
            continue
        name = m.group(1).strip()
        if "darkmode" in classes:
            dark = name
        elif "lightmode" in classes:
            light = name
        else:
            light = dark = name
    if light is None and dark is None:          # template not found, or a layout we don't know: any file link
        m = FILE_LINK.search(expanded)
        if m:
            light = dark = m.group(1).strip()
    placeholder = lambda f: f if f and "default" not in f.lower() else None   # "Rocket League default lightmode.png"
    light, dark = placeholder(light), placeholder(dark)
    return light, dark or light


def shrink(png: bytes, height: int) -> bytes:
    """Thumbnail -> WebP icon of the given pixel height (keeps transparency)."""
    from PIL import Image
    img = Image.open(io.BytesIO(png))
    img = img.convert("RGBA")
    if img.height != height:
        img = img.resize((max(1, round(img.width * height / img.height)), height), Image.LANCZOS)
    out = io.BytesIO()
    img.save(out, "WEBP", quality=90, method=6)
    return out.getvalue()


def file_key(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name).rsplit(".", 1)[0] + ".webp"


def run() -> None:
    cfg = load_config()
    lcfg = cfg["logos"]
    if not lcfg.get("enabled"):
        log.info("Logos: disabled in config.yaml")
        return
    out_dir = logo_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    now = datetime.now(timezone.utc)
    stale = (now - timedelta(days=lcfg["recheck_days"])).isoformat()
    teams = [t for t in active_teams(cfg) if t not in manifest or manifest[t].get("checked_at", "") < stale]
    teams = teams[:lcfg["max_teams_per_run"]]
    if not teams:
        log.info("Logos: all %s known teams up to date", len(manifest))
        return
    lp = Liquipedia()

    def save():
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")

    try:
        # 1. Icon file names: {{TeamIcon|name}} for many teams per call (a parse request: 1 per 30 s).
        found = {}
        for i in range(0, len(teams), 100):
            chunk = teams[i:i + 100]
            data = lp._query({"action": "expandtemplates", "prop": "wikitext",
                              "text": SEP.join("{{TeamIcon|%s}}" % t.lower() for t in chunk)},
                             "expand_logos_latest.json", limiter=lp.parse_limiter)
            if data is None:
                continue
            for team, part in zip(chunk, data["expandtemplates"]["wikitext"].split(SEP)):
                found[team] = icon_files(part)
        # 2. Thumbnail URLs for the files we don't have yet.
        files = sorted({f for pair in found.values() for f in pair if f and not (out_dir / file_key(f)).exists()})
        urls = {}
        for i in range(0, len(files), BATCH):
            data = lp._query({"action": "query", "prop": "imageinfo", "iiprop": "url",
                              "iiurlheight": lcfg["fetch_height"],
                              "titles": "|".join("File:" + f for f in files[i:i + BATCH])}, "imageinfo_logos_latest.json")
            q = (data or {}).get("query", {})
            names = {n["to"]: n["from"] for n in q.get("normalized", [])}
            for p in q.get("pages", []):
                info = (p.get("imageinfo") or [{}])[0]
                if info.get("thumburl") or info.get("url"):
                    title = names.get(p["title"], p["title"])
                    urls[title.split(":", 1)[1]] = info.get("thumburl") or info["url"]
        # 3. Download and shrink (static files, but at the API's pace all the same).
        fetched = failed = 0
        for f, url in urls.items():
            lp.limiter.wait()
            try:
                r = lp.client.session.get(url, timeout=60)
            except Exception as e:                       # network trouble: try this file next run
                log.warning("Logo %s: %s", f, type(e).__name__)
                failed += 1
                continue
            if r.status_code == 429:
                raise RateLimited(f"{url} answered 429")
            if r.status_code != 200:
                log.warning("Logo %s: HTTP %s", f, r.status_code)
                failed += 1
                continue
            try:
                (out_dir / file_key(f)).write_bytes(shrink(r.content, lcfg["height"]))
                fetched += 1
            except Exception as e:                       # not an image we can read
                log.warning("Logo %s: could not convert (%s)", f, e)
                failed += 1
        # 4. Record each team (a team whose files failed is retried next run).
        for team, (light, dark) in found.items():
            have = lambda f: f and (out_dir / file_key(f)).exists()
            if (light or dark) and not (have(light) or have(dark)):
                continue
            manifest[team] = {"light": file_key(light) if have(light) else None,
                              "dark": file_key(dark) if have(dark) else None, "checked_at": now.isoformat()}
        save()
        with_logo = sum(1 for t in teams if (manifest.get(t) or {}).get("light") or (manifest.get(t) or {}).get("dark"))
        log.info("Logos: %s teams checked, %s with a logo; %s files downloaded, %s failed",
                 len(found), with_logo, fetched, failed)
    except RateLimited as e:
        save()
        log.error("Logos: Liquipedia is rate-limiting this machine (%s); stopped, the next run continues", e)
        raise SystemExit(1)


def page_logos() -> dict:
    """team_id -> [light data URI, dark data URI or None if the same] for the dashboard."""
    import base64
    out, cache, d = {}, {}, logo_dir()

    def uri(name):
        if name not in cache:
            p = d / name
            cache[name] = "data:image/webp;base64," + base64.b64encode(p.read_bytes()).decode("ascii") if p.exists() else None
        return cache[name]

    for team, m in load_manifest().items():
        light, dark = m.get("light") or m.get("dark"), m.get("dark") or m.get("light")
        if light and uri(light):
            out[team] = [uri(light), uri(dark) if dark != light and uri(dark) else None]
    return out


if __name__ == "__main__":
    start = time.time()
    run()
    log.info("Logos step took %.0fs", time.time() - start)
