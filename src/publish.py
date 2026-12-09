"""Publish the dashboard to the website: push it to a GitHub branch that Vercel deploys.

    python -m src.publish            # push outputs/dashboard.html as index.html to the site branch

The site branch holds only the page (index.html, plus vercel.json saying it is a static page) and is replaced by a single new commit every
time, so a 2-3 MB page a day does not pile up in the repo's history. The code lives on main,
which this never touches: nothing in your working folder changes.
Vercel's production branch is set to the site branch (see README, "Website").
"""
from __future__ import annotations

import subprocess
import sys

from src.common import PROJECT_ROOT, get_logger, load_config, project_path

log = get_logger("publish")

# Served as a plain static page: no framework, no build step (overrides a Python/Node preset on the Vercel project).
VERCEL_SETTINGS = '{\n  "framework": null,\n  "buildCommand": null,\n  "installCommand": null\n}\n'


def git(*args: str, data: bytes | None = None) -> str:
    result = subprocess.run(["git", *args], cwd=PROJECT_ROOT, input=data, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout.decode().strip()


def publish(cfg: dict) -> None:
    pcfg = cfg["publish"]
    page = project_path(cfg["dashboard"]["output"])
    if not page.exists():
        raise SystemExit(f"{page} not found: run python -m src.dashboard first")
    # Build the commit from git objects directly: no checkout, no change to the working folder.
    blob = git("hash-object", "-w", str(page))
    settings = git("hash-object", "-w", "--stdin", data=VERCEL_SETTINGS.encode())
    tree = git("mktree", data=f"100644 blob {blob}\tindex.html\n100644 blob {settings}\tvercel.json\n".encode())
    remote_ref = f"refs/heads/{pcfg['branch']}"
    try:   # skip the push if the live page is already identical
        if git("rev-parse", f"{pcfg['remote']}/{pcfg['branch']}^{{tree}}") == tree:
            log.info("Site unchanged; nothing to publish")
            return
    except RuntimeError:
        pass   # first publish: the site branch does not exist yet
    commit = git("commit-tree", tree, "-m", "Update dashboard")
    git("push", "--force", pcfg["remote"], f"{commit}:{remote_ref}")
    git("fetch", pcfg["remote"], f"{remote_ref}:refs/remotes/{pcfg['remote']}/{pcfg['branch']}")
    log.info("Published %s to %s/%s (%.1f MB)", page.name, pcfg["remote"], pcfg["branch"], page.stat().st_size / 1e6)


def main():
    try:
        publish(load_config())
    except RuntimeError as exc:
        log.error("Publish failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
