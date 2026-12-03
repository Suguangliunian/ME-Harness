"""CLI for a single FunCAD project or a directory of projects."""
import argparse
import json
import sys
from pathlib import Path
from .reporting import generate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="project directory, projects/, run archive, or batch root")
    parser.add_argument("--output", "-o", type=Path, required=True, help="report directory outside raw projects")
    parser.add_argument("--baseline", type=Path, help="previous batch_scoreboard.json or its report directory")
    args = parser.parse_args(argv)
    try:
        batch = generate(args.input, args.output, args.baseline)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"funcad_scoring: {exc}\n")
    print(json.dumps({"projects": batch["project_count"], "rubric": batch["rubric"],
                      "scoreboard": str(args.output.resolve() / "batch_scoreboard.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
