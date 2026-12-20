"""Re-integrate complete submitted joint batches under the current controller rules."""

import argparse
import json
from pathlib import Path

from lab.audit import audit
from lab.cli import _verify
from lab.experiment import dump


def check(source):
    row = json.loads((source / "episode.json").read_text())
    if row["interface"] not in ("joints", "servo") or not row["calls"]:
        raise ValueError("This check requires recorded numeric model replies")
    _verify(source.name, row, None)
    executed = [step["action"] for step in row["trajectory"]]
    sent = []
    for call in row["calls"]:
        response = call.get("response")
        if not isinstance(response, dict) or response.get("skills") != []:
            raise ValueError("Missing or non-numeric response batch")
        sent.extend(response["joints"])
    if sent[: len(executed)] != executed or len(sent) > row["initial"]["remaining"]:
        raise ValueError("Submitted commands must match the executed prefix and budget")
    report = audit(
        row["task"],
        row["seed"],
        row["level"],
        interface=row["interface"],
        actions=sent,
        blueprint=row.get("blueprint"),
    )
    return {
        "original_executed": len(executed),
        "submitted": len(sent),
        "original_success": row["success"],
        "complete_batch_audit": report,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new output file")
    result = check(args.source)
    dump(args.out, result)
    raise SystemExit(int(not result["complete_batch_audit"]["passed"]))
