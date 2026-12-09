"""Tests for the Liquipedia wikitext parser, using snippets copied from real RLCS pages."""
from src.clean.parse_liquipedia import parse_match_date, parse_page, split_params

MATCH_2024 = """
==Results==
===Swiss Stage===
{{matchlist|id=F3rq3P0Wf1|title=Round 1 Matches
|M1={{Match
  |opponent1={{TeamOpponent|kc|score=3}}
  |opponent2={{TeamOpponent|suhhh|score=0}}
  |map1={{Map |map=Mannfield (Night) |score1=3|score2=1 |ot=|otlength= }}
  |map2={{Map |map=Mannfield (Night) |score1=4|score2=2 |ot=|otlength= }}
  |map3={{Map |map=Utopia Coliseum (Dusk) |score1=3|score2=0 |ot=|otlength= }}
  |map4={{Map |map= |score1=|score2= }}
  |finished=true
  |ballchasing=kc-vs-suh-cynh89n27a
  |date=February 9, 2024 - 16:00 {{Abbr/GMT}}
}}
}}
"""

FORFEIT = """
{{matchlist|id=WIMER2GAR3|title=Round 3
|M1={{Match
|opponent1={{TeamOpponent|sandrock gaming|score=W}}
|opponent2={{teamOpponent|25esports|score=FF}}
  |map1={{Map |map= |score1=|score2= }}
|date=January 28, 2022 - 15:45 {{Abbr/GMT}}
}}
}}
"""

MULTI_SET_FINAL = """
|R3M1={{Match
  |opponent1={{TeamOpponent|faze clan|score=4|score2=1}}
  |opponent2={{TeamOpponent|nrg|score=1|score2=4}}
  |map1={{Map |header=Series 1: 4-1 |score1=1|score2=0 }}
  |map2={{Map |score1=0|score2=1 }}
  |map3={{Map |score1=2|score2=1 }}
  |map4={{Map |score1=3|score2=2 }}
  |map5={{Map |score1=5|score2=0 }}
  |map6={{Map |header=Series 2: 1-4 |score1=2|score2=3 }}
  |map7={{Map |score1=1|score2=0 }}
  |map8={{Map |score1=3|score2=4 }}
  |map9={{Map |score1=2|score2=4 }}
  |map10={{Map |score1=0|score2=1 |ot=true|otlength=+0:42 }}
}}
"""


def test_split_params_respects_nested_templates():
    pos, named = split_params("TeamOpponent|kc|score={{abbr|3}}|x=[[a|b]]")
    assert pos == ["kc"]
    assert named == {"score": "{{abbr|3}}", "x": "[[a|b]]"}


def test_parses_match_games_and_link():
    m = parse_page("Test", MATCH_2024)["matches"][0]
    assert [o["code"] for o in m["opponents"]] == ["kc", "suhhh"]
    assert m["series_score"] == [3, 0]
    assert [(g["score1"], g["score2"]) for g in m["games"]] == [(3, 1), (4, 2), (3, 0)]  # empty map4 dropped
    assert m["ballchasing_group"] == "kc-vs-suh-cynh89n27a"
    assert m["stage"] == "Results > Swiss Stage"
    assert m["date"]["utc"] == "2024-02-09T16:00:00Z"
    assert not m["is_forfeit"]


def test_forfeit_and_lowercase_template_name():
    m = parse_page("Test", FORFEIT)["matches"][0]
    assert m["is_forfeit"]
    assert m["opponents"][1]["code"] == "25esports"   # {{teamOpponent}} with lower-case t
    assert m["games"] == []


def test_multi_set_final_is_split_into_series():
    sets = parse_page("Test", MULTI_SET_FINAL)["matches"]
    assert [s["set_number"] for s in sets] == [1, 2]
    assert sets[0]["series_score"] == [4, 1] and len(sets[0]["games"]) == 5
    assert sets[1]["series_score"] == [1, 4] and len(sets[1]["games"]) == 5
    assert sets[1]["games"][-1]["overtime"]


def test_date_time_zones_convert_to_utc():
    assert parse_match_date("November 28, 2025 - 17:10 {{Abbr/AEDT}}")["utc"] == "2025-11-28T06:10:00Z"
    assert parse_match_date("March 28, 2024 - 13:00 {{Abbr/CET}}")["utc"] == "2024-03-28T12:00:00Z"
    unknown = parse_match_date("March 28, 2024 - 13:00 {{Abbr/XYZ}}")
    assert unknown["utc"] == "2024-03-28T13:00:00Z" and not unknown["tz_known"]


def test_title_season_finds_the_season_anywhere_in_the_path():
    """Liquipedia moved 2027 under 'Club Championship/', one level deeper than earlier seasons."""
    from src.common import title_season
    root = "Rocket League Championship Series"
    assert title_season(f"{root}/2026/Major 1") == ("2026", "Major 1")
    assert title_season(f"{root}/2021-22/Fall/Europe") == ("2021-22", "Fall")
    assert title_season(f"{root}/Club Championship/2027/Kick-Off/Europe") == ("2027", "Kick-Off")
    assert title_season(f"{root}/Club Championship") == (None, None)
