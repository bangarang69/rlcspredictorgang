"""Parse cached Liquipedia wikitext into plain Python dicts (events, matches, games, rosters).

Liquipedia pages are written in MediaWiki template syntax, e.g.

    |M1={{Match
      |opponent1={{TeamOpponent|kc|score=3}}
      |map1={{Map |map=Mannfield (Night) |score1=3|score2=1 |ot=|otlength= }}
      |ballchasing=kc-vs-suh-cynh89n27a
      |date=February 9, 2024 - 16:00 {{Abbr/GMT}}
    }}

The helpers below find templates by matching {{ and }} pairs, then split their parameters.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Time-zone abbreviations Liquipedia uses in match dates, as hours from UTC.
TZ_OFFSETS = {
    "UTC": 0, "GMT": 0, "WET": 0, "BST": 1, "WEST": 1, "CET": 1, "CEST": 2, "EET": 2, "EEST": 3,
    "MSK": 3, "AST": 3, "GST": 4, "PKT": 5, "IST": 5.5, "WIB": 7, "ICT": 7, "SGT": 8, "PHT": 8,
    "CST_CN": 8, "HKT": 8, "AWST": 8, "JST": 9, "KST": 9, "ACST": 9.5, "ACDT": 10.5, "AEST": 10,
    "AEDT": 11, "NZST": 12, "NZDT": 13, "SAST": 2, "CAT": 2, "EAT": 3, "WAT": 1,
    "BRT": -3, "ART": -3, "CLT": -4, "CLST": -3, "EST": -5, "EDT": -4, "CST": -6, "CDT": -5,
    "MST": -7, "MDT": -6, "PST": -8, "PDT": -7,
}
FORFEIT_SCORES = {"W", "FF", "L", "DQ"}


# ---------- generic template helpers ----------
def strip_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def find_templates(text: str, name: str) -> list[tuple[int, int, str]]:
    """Return (start, end, body) for each {{name ...}} in text. Body excludes the outer braces."""
    results = []
    # MediaWiki ignores case on the first letter of a template name ({{teamOpponent}} == {{TeamOpponent}}).
    pattern = "[" + name[0].upper() + name[0].lower() + "]" + re.escape(name[1:])
    for m in re.finditer(r"\{\{\s*" + pattern + r"\s*(?=[|\n}])", text):
        depth, i = 0, m.start()
        while i < len(text) - 1:
            pair = text[i:i + 2]
            if pair == "{{":
                depth, i = depth + 1, i + 2
            elif pair == "}}":
                depth, i = depth - 1, i + 2
                if depth == 0:
                    results.append((m.start(), i, text[m.start() + 2:i - 2]))
                    break
            else:
                i += 1
    return results


def split_params(body: str) -> tuple[list[str], dict[str, str]]:
    """Split a template body on top-level '|'. Returns (positional args, named args)."""
    parts, depth, current, i = [], 0, [], 0
    while i < len(body):
        pair = body[i:i + 2]
        if pair in ("{{", "[["):
            depth += 1; current.append(pair); i += 2; continue
        if pair in ("}}", "]]"):
            depth -= 1; current.append(pair); i += 2; continue
        if body[i] == "|" and depth == 0:
            parts.append("".join(current)); current = []
        else:
            current.append(body[i])
        i += 1
    parts.append("".join(current))
    positional, named = [], {}
    for part in parts[1:]:                      # parts[0] is the template name
        key, sep, value = part.partition("=")
        if sep and re.fullmatch(r"\s*[\w ]+\s*", key) and "{{" not in key:
            named[key.strip()] = value.strip()
        else:
            positional.append(part.strip())
    return positional, named


def first_template(text: str, name: str) -> tuple[list[str], dict[str, str]] | None:
    found = find_templates(text, name)
    return split_params(found[0][2]) if found else None


def plain_text(value: str) -> str:
    """Drop templates/links markup: '{{hiddenSort|Group A}}' -> 'Group A', '[[X|Y]]' -> 'Y'."""
    value = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", value)
    value = re.sub(r"\{\{[^{}|]*\|([^{}]*)\}\}", r"\1", value)
    value = re.sub(r"\{\{[^{}]*\}\}", "", value)
    return value.strip()


def to_int(value: str | None) -> int | None:
    value = (value or "").strip()
    return int(value) if value.lstrip("-").isdigit() else None


# ---------- dates ----------
def parse_match_date(raw: str | None) -> dict:
    """'February 9, 2024 - 16:00 {{Abbr/GMT}}' -> {'utc': '2024-02-09T16:00:00Z', 'has_time': True, ...}."""
    result = {"utc": None, "has_time": False, "tz": None, "tz_known": False}
    if not raw:
        return result
    tz_match = re.search(r"\{\{Abbr/(\w+)\}\}", raw)
    tz = tz_match.group(1).upper() if tz_match else None
    text = re.sub(r"\{\{[^}]*\}\}", "", raw).strip()
    for fmt, has_time in (("%B %d, %Y - %H:%M", True), ("%b %d, %Y - %H:%M", True), ("%Y-%m-%d %H:%M", True),
                          ("%B %d, %Y", False), ("%Y-%m-%d", False)):
        try:
            dt = datetime.strptime(text, fmt)
        except ValueError:
            continue
        result.update(has_time=has_time, tz=tz)
        if tz in TZ_OFFSETS:
            dt = dt - timedelta(hours=TZ_OFFSETS[tz])
            result["tz_known"] = True
        result["utc"] = dt.replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return result
    return result


# ---------- page-level parsing ----------
def _headings(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), len(m.group(1)), plain_text(m.group(2)))
            for m in re.finditer(r"^(={2,6})\s*(.*?)\s*\1\s*$", text, flags=re.M)]


def _heading_path(headings, pos: int) -> str:
    path: dict[int, str] = {}
    for start, level, title in headings:
        if start > pos:
            break
        path = {lvl: t for lvl, t in path.items() if lvl < level}
        path[level] = title
    return " > ".join(path[k] for k in sorted(path))


def _opponent_params(value: str) -> tuple[list[str], dict[str, str]]:
    return first_template(value, "TeamOpponent") or first_template(value, "Opponent") or ([], {})


def _parse_opponent(value: str) -> dict:
    pos, named = _opponent_params(value)
    code = pos[0].strip() if pos else named.get("template") or None
    return {"code": code if code and code.lower() != "tbd" else None, "score_raw": named.get("score", "").strip()}


def _parse_games(named: dict) -> list[dict]:
    games = []
    for n in range(1, 30):
        if f"map{n}" not in named:
            continue
        parsed = first_template(named[f"map{n}"], "Map")
        if not parsed:
            continue
        _, m = parsed
        s1, s2 = to_int(m.get("score1")), to_int(m.get("score2"))
        if s1 is None or s2 is None:
            continue
        games.append({"game_number": n, "map": m.get("map") or None, "score1": s1, "score2": s2,
                      "overtime": (m.get("ot") or "").lower() in ("true", "1", "yes"),
                      "ot_length": m.get("otlength") or None, "header": m.get("header") or None})
    return games


def _split_sets(match: dict, opp_named: list[dict]) -> list[dict]:
    """Some 2021-22 grand finals hold several Bo7 'sets' in one entry (score, score2, score3 per team).
    Split them into one match per set, using the map 'header' that starts each set."""
    if not all("score2" in named for named in opp_named):
        return [match]
    sets, current = [], []
    for g in match["games"]:
        if g["header"] and current:
            sets.append(current); current = []
        current.append(g)
    if current:
        sets.append(current)
    out = []
    for n, games in enumerate(sets, 1):
        score_key = "score" if n == 1 else f"score{n}"
        part = dict(match, match_key=f"{match['match_key']}#set{n}", games=games, set_number=n,
                    series_score=[to_int(named.get(score_key)) for named in opp_named])
        out.append(part)
    return out


def parse_page(title: str, wikitext: str) -> dict:
    text = strip_comments(wikitext)
    infobox = first_template(text, "Infobox league")
    headings = _headings(text)
    containers = []
    for name in ("matchlist", "Bracket"):
        for start, end, body in find_templates(text, name):
            _, named = split_params(body)
            containers.append((start, end, named.get("id"), named.get("title") or named.get("matchsection")))

    matches, seen_keys = [], set()
    for start, end, body in find_templates(text, "Match"):
        _, named = split_params(body)
        param_key = re.search(r"\|\s*(\w+)\s*=\s*$", text[max(0, start - 60):start])
        container = next((c for c in containers if c[0] < start < c[1]), (None, None, None, None))
        key = f"{title}#{container[2] or 'x'}#{param_key.group(1) if param_key else start}"
        while key in seen_keys:
            key += "+"
        seen_keys.add(key)
        opponents = [_parse_opponent(named.get("opponent1", "")), _parse_opponent(named.get("opponent2", ""))]
        scores = [o["score_raw"] for o in opponents]
        match = {
            "match_key": key,
            "page": title,
            "stage": _heading_path(headings, start),
            "container_title": container[3],
            "opponents": opponents,
            "series_score": [to_int(s) for s in scores],
            "is_forfeit": any(s.upper() in FORFEIT_SCORES for s in scores if s),
            "forfeit_scores": scores if any(s.upper() in FORFEIT_SCORES for s in scores if s) else None,
            "games": _parse_games(named),
            "date": parse_match_date(named.get("date")),
            "date_raw": named.get("date"),
            "bestof": to_int(named.get("bestof")),
            "finished": (named.get("finished") or "").lower() == "true",
            "ballchasing_group": (named.get("ballchasing") or "").strip() or None,
            "set_number": None,
        }
        opp_named = [_opponent_params(named.get(k, ""))[1] for k in ("opponent1", "opponent2")]
        matches.extend(_split_sets(match, opp_named))

    return {"title": title,
            "infobox": infobox[1] if infobox else None,
            "matches": matches,
            "rosters": _parse_rosters(text)}


def _parse_rosters(text: str) -> list[dict]:
    rosters = []
    # Newer format: {{TeamParticipants |{{Opponent|Team Name |players={{Persons |{{Person|Name}} ...}} }} }}
    for _, _, block in find_templates(text, "TeamParticipants"):
        for _, _, opp in find_templates(block, "Opponent"):
            pos, named = split_params(opp)
            if not pos:
                continue
            players = []
            for _, _, person in find_templates(named.get("players", ""), "Person"):
                p_pos, p_named = split_params(person)
                if not p_pos or p_named.get("type") == "staff":
                    continue
                players.append({"name": p_pos[0], "link": p_named.get("link") or p_pos[0],
                                "role": p_named.get("role") or "player"})
            rosters.append({"team": plain_text(pos[0]), "players": players})
    # Older format: {{TeamCard |team=Name |p1=.. |p2=.. |p3=.. |s4=sub |c=coach}}
    for _, _, card in find_templates(text, "TeamCard"):
        _, named = split_params(card)
        if not named.get("team"):
            continue
        players = []
        for key, value in named.items():
            m = re.fullmatch(r"([ps])(\d+)", key)
            if m and value:
                players.append({"name": plain_text(value), "link": named.get(f"{key}link") or plain_text(value),
                                "role": "player" if m.group(1) == "p" else "substitute"})
        rosters.append({"team": plain_text(named["team"]), "players": players})
    return rosters


def load_parsed_pages(pages_dir: Path) -> list[dict]:
    """Parse every cached page and attach the event it belongs to.

    A page with an 'Infobox league' is an event. Subpages without one (e.g. '.../Double Elimination')
    belong to the closest parent page that has one.
    """
    pages = []
    for f in sorted(pages_dir.glob("*.json")):
        raw = json.loads(f.read_text(encoding="utf-8"))
        parsed = parse_page(raw["title"], raw["wikitext"])
        parsed["revid"] = raw["revid"]
        pages.append(parsed)
    with_infobox = {p["title"] for p in pages if p["infobox"]}
    for p in pages:
        title = p["title"]
        while title and title not in with_infobox:
            title = title.rsplit("/", 1)[0] if "/" in title else None
        p["event_title"] = title
    return pages
