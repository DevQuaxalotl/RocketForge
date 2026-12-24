"""Check that this checkout can be published as a public release: its save format must be a released one.

Run it before pushing to the public repository; see DESIGN-8 in Documentation/CodeStandards.md.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAVE_FORMAT_HEADER = ROOT / "ForgeTraining/Learner/Inference/src/public/RocketForgeInference/Core/SaveFormat.h"
SAVE_FORMAT_PATTERN = r"SAVE_FORMAT_VERSION = \{\.release = (\d+)(?:, \.devRevision = (\d+))?\};"


def main():
    match = re.search(SAVE_FORMAT_PATTERN, SAVE_FORMAT_HEADER.read_text(encoding="utf-8"))
    if not match:
        print(f"Can't find SAVE_FORMAT_VERSION in {SAVE_FORMAT_HEADER}")
        return 1

    release, dev_revision = int(match[1]), int(match[2] or 0)
    if dev_revision != 0:
        print(f"Not ready to release: the save format is still {release}-dev.{dev_revision}.")
        print(f"Drop devRevision in SaveFormat.h, so the format becomes {release}, and convert the public bots with upgrade-saves.")
        return 1

    print(f"Ready to release with save format {release}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
