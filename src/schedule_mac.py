"""Daily run on macOS with launchd (the Mac equivalent of Windows Task Scheduler).

    python -m src.schedule_mac install     # run `python -m src.run_all` every day at schedule.daily_time
    python -m src.schedule_mac status      # is it installed, is it running, how did the last run end
    python -m src.schedule_mac run-now     # start the scheduled job immediately (same environment as the daily run)
    python -m src.schedule_mac pause       # stop any run in progress and skip daily runs (survives restarts)
    python -m src.schedule_mac resume      # start daily runs again
    python -m src.schedule_mac uninstall

If the Mac is asleep at that time, the run starts when it wakes; if it is shut down, that day is skipped.
While a run is in progress the Mac is kept awake (closing a laptop's lid still puts it to sleep).
Output goes to outputs/logs/launchd.out as well as the usual outputs/logs/pipeline.log.
Re-run `install` after moving the project folder or changing the time.
"""
from __future__ import annotations

import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path

from src.common import PROJECT_ROOT, load_config

LABEL = "com.rlcs-predictor.daily"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
DOMAIN = f"gui/{os.getuid()}"


def launchctl(*args, check=False) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=check)


def install(cfg):
    hour, minute = (int(x) for x in cfg["schedule"]["daily_time"].split(":"))
    log = PROJECT_ROOT / "outputs" / "logs" / "launchd.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    job = {
        "Label": LABEL,
        # caffeinate keeps the Mac from going to sleep until the run ends; without it, idle sleep
        # freezes the run part-way (a 1-hour run then takes all day, or fails offline on a dark wake).
        # sys.executable is this project's .venv python when run as documented.
        "ProgramArguments": ["/usr/bin/caffeinate", "-is", sys.executable, "-W", "ignore", "-m", "src.run_all"],
        "WorkingDirectory": str(PROJECT_ROOT),
        "StartCalendarInterval": {"Hour": hour, "Minute": minute},
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }
    launchctl("bootout", DOMAIN, str(PLIST))          # replace an older version, if any
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps(job))
    launchctl("bootstrap", DOMAIN, str(PLIST), check=True)
    print(f"Installed: runs daily at {hour:02d}:{minute:02d}. Log: {log}")


def status():
    if not PLIST.exists():
        print("Not installed.")
        return
    if f'"{LABEL}" => disabled' in launchctl("print-disabled", DOMAIN).stdout:
        print("Paused (resume with: python -m src.schedule_mac resume)")
        return
    out = launchctl("print", f"{DOMAIN}/{LABEL}").stdout
    keep = ("state =", "last exit code", "runs =")
    print("\n".join(line.strip() for line in out.splitlines() if line.strip().startswith(keep)) or out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["install", "status", "run-now", "pause", "resume", "uninstall"])
    action = parser.parse_args().action
    if action == "install":
        install(load_config())
    elif action == "status":
        status()
    elif action == "pause":
        launchctl("bootout", DOMAIN, str(PLIST))          # stops a run in progress too
        launchctl("disable", f"{DOMAIN}/{LABEL}")         # stays off after a restart
        print("Paused. Resume with: python -m src.schedule_mac resume")
    elif action == "resume":
        launchctl("enable", f"{DOMAIN}/{LABEL}")
        launchctl("bootstrap", DOMAIN, str(PLIST), check=True)
        print("Resumed: daily runs are back on.")
    elif action == "run-now":
        launchctl("kickstart", f"{DOMAIN}/{LABEL}", check=True)
        print("Started. Follow it with: tail -f outputs/logs/launchd.out")
    else:
        launchctl("bootout", DOMAIN, str(PLIST))
        PLIST.unlink(missing_ok=True)
        print("Uninstalled.")


if __name__ == "__main__":
    main()
