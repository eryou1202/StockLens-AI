"""Compatibility entry point for the offline v2 migration."""
import sys

if __name__ == "__main__":
    from v2_data_ops import main
    raise SystemExit(main(["migrate", *sys.argv[1:]]))
