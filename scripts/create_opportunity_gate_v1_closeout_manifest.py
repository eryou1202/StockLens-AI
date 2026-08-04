from __future__ import annotations

import argparse

from src.research.opportunity_gate_closeout import (
    CLOSEOUT_MANIFEST,
    PROJECT_ROOT,
    build_opportunity_gate_v1_closeout_manifest,
    write_opportunity_gate_v1_closeout_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create the Opportunity Gate v1 closeout manifest from frozen artifacts"
    )
    parser.add_argument("--output", default=str(CLOSEOUT_MANIFEST))
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest = build_opportunity_gate_v1_closeout_manifest(args.project_root)
    path = write_opportunity_gate_v1_closeout_manifest(
        manifest,
        manifest_path=args.output,
        project_root=args.project_root,
    )
    print("Opportunity Gate v1 Closeout Manifest")
    print("Output: " + str(path))
    print("Warnings: " + str(len(manifest["warnings"])))


if __name__ == "__main__":
    main()
