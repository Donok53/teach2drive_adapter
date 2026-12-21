#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from teach2drive_adapter.real_vehicle_calibration import audit_pair


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a real-vehicle-compatible dynamics pair")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    report = audit_pair(args.source, args.target)
    print(json.dumps(report, indent=2), flush=True)
    if not report["exact_control_pairing"]:
        raise SystemExit("source and target controls are not exactly paired")


if __name__ == "__main__":
    main()
