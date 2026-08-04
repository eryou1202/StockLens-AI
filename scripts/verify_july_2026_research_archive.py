from __future__ import annotations

import argparse
import json

from src.research.july_research_archive import (
    ARCHIVE_MANIFEST,
    PROJECT_ROOT,
    verify_july_2026_research_archive,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only verification for the July 2026 research archive"
    )
    parser.add_argument("--manifest", default=str(ARCHIVE_MANIFEST))
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    return parser


def execute(args: argparse.Namespace) -> dict:
    return verify_july_2026_research_archive(
        manifest_path=args.manifest,
        project_root=args.project_root,
    )


def main() -> None:
    report = execute(build_parser().parse_args())
    print("July 2026 Research Archive")
    print("Archive ready: " + str(report["archive_ready"]).upper())
    print("Checked files: " + str(report["checked_file_count"]))
    print("Hash matches: " + str(report["hash_match_count"]))
    print("Hash mismatches: " + str(report["hash_mismatch_count"]))
    print("Immutable checked files: " + str(report["immutable_checked_file_count"]))
    print("Immutable hash matches: " + str(report["immutable_hash_match_count"]))
    print("Immutable hash mismatches: " + str(report["immutable_hash_mismatch_count"]))
    print("Mutable references checked: " + str(report["mutable_reference_checked_count"]))
    print("Mutable reference hash matches: " + str(report["mutable_reference_hash_match_count"]))
    print("Mutable reference drift: " + str(report["mutable_reference_drift_count"]))
    print("Next trigger: " + report["next_operational_trigger"])
    if report["blocking_reasons"]:
        print(json.dumps(report["blocking_reasons"], ensure_ascii=False))


if __name__ == "__main__":
    main()
