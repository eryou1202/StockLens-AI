from __future__ import annotations

import argparse
import json

from src.research.opportunity_gate_closeout import (
    CLOSEOUT_MANIFEST,
    PROJECT_ROOT,
    verify_opportunity_gate_v1_closeout,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only verification for the Opportunity Gate v1 research closeout"
    )
    parser.add_argument("--manifest", default=str(CLOSEOUT_MANIFEST))
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    return parser


def execute(args: argparse.Namespace) -> dict:
    return verify_opportunity_gate_v1_closeout(
        manifest_path=args.manifest,
        project_root=args.project_root,
    )


def main() -> None:
    report = execute(build_parser().parse_args())
    print("Opportunity Gate v1 Research Closeout")
    print("Closeout ready: " + str(report["closeout_ready"]).upper())
    print("Checked files: " + str(report["checked_file_count"]))
    print("Hash matches: " + str(report["hash_match_count"]))
    print("Hash mismatches: " + str(report["hash_mismatch_count"]))
    print("Immutable checked files: " + str(report["immutable_checked_files"]))
    print("Immutable hash matches: " + str(report["immutable_hash_matches"]))
    print("Immutable hash mismatches: " + str(report["immutable_hash_mismatches"]))
    print("Mutable references checked: " + str(report["mutable_references_checked"]))
    print("Mutable reference drifts: " + str(report["mutable_reference_drifts"]))
    print("Next trigger: " + report["next_operational_trigger"])
    if report["warnings"]:
        print(json.dumps(report["warnings"], ensure_ascii=False))
    if report["blocking_reasons"]:
        print(json.dumps(report["blocking_reasons"], ensure_ascii=False))


if __name__ == "__main__":
    main()
