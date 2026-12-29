"""Audit this source tree for release. Exit status: 0 pass, 1 fail, 2 invalid arguments."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from gguf_gemm.release_gate import EvidenceTier, RegressionVerdict, run_release_regression_gate

REPO = Path(__file__).resolve().parents[1]


def run_regression_cli(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, help="JSON results of a GPU run, for tier2_package_verified")
    parser.add_argument(
        "--evidence-tier", type=EvidenceTier, choices=list(EvidenceTier), default=EvidenceTier.PUBLISHED_BASELINE
    )
    args = parser.parse_args(argv)
    if (args.receipt is not None) != (args.evidence_tier is EvidenceTier.TIER2_PACKAGE_VERIFIED):
        parser.error(f"--receipt and --evidence-tier {EvidenceTier.TIER2_PACKAGE_VERIFIED} go together")
    receipt = None
    if args.receipt is not None:
        if not args.receipt.is_file():
            parser.error("the receipt file does not exist")
        receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
        if not isinstance(receipt, dict):
            parser.error("the receipt is not a JSON object")
    report = run_release_regression_gate(REPO, receipt)
    result = {
        "evidence_tier": args.evidence_tier,
        "findings": [{"detail": finding.detail, "fault": finding.fault} for finding in report.findings],
        "outlier_passes": report.outlier_passes,
        "verdict": report.verdict,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if report.verdict is RegressionVerdict.PASS else 1


if __name__ == "__main__":
    sys.exit(run_regression_cli(sys.argv[1:]))
