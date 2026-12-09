"""The replay-folder walk must not replace a good tree when the API or network fails."""
import json

from src.ingest.ballchasing import Ballchasing


def make_walker(tmp_path, children):
    bc = Ballchasing.__new__(Ballchasing)          # skip __init__: no API key or network needed
    bc.cfg = {"rlcs_season_groups": {"2026": "root"}}
    bc.raw = tmp_path
    bc.client = type("Client", (), {"stats": {}})()
    bc._children = lambda group_id, refresh: children(group_id)
    return bc


def test_failed_walk_keeps_previous_tree(tmp_path):
    good = {"season": "2026", "root": "root", "nodes": [{"id": "s1", "name": "Series 1", "parent_id": "root",
            "path": ["Series 1"], "depth": 1, "direct_replays": 5, "indirect_replays": 5}], "walked_at": "x"}
    (tmp_path / "tree_2026.json").write_text(json.dumps(good), encoding="utf-8")
    make_walker(tmp_path, lambda gid: None).walk_trees()
    assert json.loads((tmp_path / "tree_2026.json").read_text(encoding="utf-8"))["nodes"] == good["nodes"]


def test_successful_walk_writes_tree(tmp_path):
    child = {"id": "s1", "name": "Series 1", "direct_replays": 5, "indirect_replays": 5}
    make_walker(tmp_path, lambda gid: [child] if gid == "root" else []).walk_trees()
    nodes = json.loads((tmp_path / "tree_2026.json").read_text(encoding="utf-8"))["nodes"]
    assert [n["id"] for n in nodes] == ["s1"]
