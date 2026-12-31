"""What the check_*.py scripts share: how they refuse, and their command line.

Nothing that reads a module is here. Each checker does that by itself, so that no mistake can blind two of
them, and none shares code with the script that it checks.
"""
from pathlib import Path
import sys


class Refused(Exception):
    pass


def refuse(why, *lines):
    raise Refused("\n    ".join([why, *(line[:300] for line in lines)]))


def need(condition, why, *lines):
    if not condition:
        refuse(why, *lines)


def compare_files(check, report):
    """Check the two files on the command line, and print the numbers that `check` returns as `report` says."""
    before, after = (open(p, encoding="utf-8", newline="").read() for p in sys.argv[1:])
    try:
        numbers = check(before, after)
    except Refused as e:
        sys.exit(f"{Path(sys.argv[0]).name}: {e}")
    print(report.format(*numbers))
