"""Guardian for staging/market_data_upgrade_v2 isolation.

This module deliberately scans only the staging sources, and never writes to
production paths. It is imported by the test suite as a contract check.
"""
from __future__ import annotations

import re
from pathlib import Path

STAGING = Path(__file__).resolve().parent

# Patterns that would indicate dangerous production mutation if present as
# executable code (comments/strings are not excluded by the simple scan; smoke
# report text lives outside this module).
_FORBIDDEN_WRITE = re.compile(
    r"(?:Store\s*\([^)]*ROOT|store\.write\(|open\([^)]*['\"]w[ab+]?['\"]|"
    r"to_parquet\([^)]*data/v2|shutil\.(?:copy|move)|os\.remove|Path\.unlink|"
    r"git\s+(?:commit|push|reset|add)|remove\(|rmtree\()"
)
_GIT_WRITE = re.compile(r"git\s+(?:commit|push|reset|add|checkout\s+--|clean\s+-fd)")


def check_staging(source: str | None = None) -> dict:
    """Return isolation audit for staging providers/tests."""
    roots = [STAGING / "providers"]
    hits: list[str] = []
    git_write = False
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for m in _FORBIDDEN_WRITE.finditer(text):
                hits.append(f"{path.relative_to(STAGING)}: {m.group(0)[:60]}")
            if "git" in text and _GIT_WRITE.search(text):
                git_write = True
    if source is not None and _GIT_WRITE.search(source):
        git_write = True
    return {
        "ok": len(hits) == 0,
        "hits": hits,
        "has_parallel_git_write": git_write,
    }
