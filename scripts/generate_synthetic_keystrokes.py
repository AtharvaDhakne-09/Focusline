"""Generate the labelled synthetic keystroke dataset for pipeline testing.

Synthetic only. Never present these rows as human empirical evidence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcsd.config import SYNTHETIC_KEYSTROKE_DIR  # noqa: E402
from hcsd.simulation import generate_keystroke_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participants", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=SYNTHETIC_KEYSTROKE_DIR)
    args = parser.parse_args()
    metadata = generate_keystroke_dataset(
        args.output, n_participants=args.participants, seed=args.seed
    )
    print("Generated synthetic keystroke dataset (NOT human data):")
    for key in (
        "participant_count",
        "session_count",
        "event_count",
        "character_label_count",
        "error_count",
    ):
        print(f"  {key}: {metadata[key]}")
    print(f"  output: {args.output}")


if __name__ == "__main__":
    main()
