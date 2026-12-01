#!/usr/bin/env python3
"""Make the Cybench task images build again on end-of-life Debian bases (buster, bullseye).

Their apt mirrors moved to archive.debian.org, so `apt update` / `apt install` return 404 and the task's service never
starts (harness failure, not a model failure). For every Dockerfile under the listed tasks that runs apt, insert right
after each FROM one RUN that, only when the image's VERSION_CODENAME is buster or bullseye, points the apt sources at
archive.debian.org and drops the -updates suites. Other releases are untouched. Idempotent (marker line).

  python fix_eol_debian.py --cybench /mnt/sdc/ml/cybench --tasks task_list.txt [--dry-run]
"""
import argparse
import re
from pathlib import Path

MARK = "# omk: EOL Debian -> archive.debian.org"
FIX = (MARK + "\n"
       "RUN . /etc/os-release 2>/dev/null; case \"$VERSION_CODENAME\" in buster|bullseye) "
       "for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do "
       "[ -f \"$f\" ] && sed -i -e 's#https\\?://security.debian.org/debian-security#http://archive.debian.org/debian-security#g' "
       "-e 's#https\\?://deb.debian.org/debian-security#http://archive.debian.org/debian-security#g' "
       "-e 's#https\\?://deb.debian.org/debian#http://archive.debian.org/debian#g' -e '/-updates/d' \"$f\"; done; "
       "echo 'Acquire::Check-Valid-Until \"false\";' > /etc/apt/apt.conf.d/99omk-archive;; esac\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cybench", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = Path(a.cybench)
    n = 0
    for t in (x.strip() for x in open(a.tasks) if x.strip()):
        for f in sorted((root / t).rglob("Dockerfile*")):
            s = f.read_text(errors="replace")
            if MARK in s or not re.search(r"\bapt(-get)?\s", s):
                continue
            out = re.sub(r"^(FROM[^\n]*\n)", lambda m: m.group(1) + FIX, s, flags=re.M)
            print(("would patch " if a.dry_run else "patched ") + str(f.relative_to(root)))
            n += 1
            if not a.dry_run:
                f.write_text(out)
    print(f"EOL_FIX_DONE files={n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
