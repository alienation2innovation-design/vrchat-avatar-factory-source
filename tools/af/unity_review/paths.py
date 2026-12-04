"""Where things are. Everything overridable by environment so a clean checkout / another project works."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TOOLS = Path(__file__).resolve().parent
TEMPLATE = REPO / "unity" / "review" / "AFReview"                                                    # tracked Unity-side source
PROJECT = Path(os.environ.get("AF_REVIEW_PROJECT", REPO / "builds" / "_unity" / "lord-z-replay-r1"))  # the review Unity project
WORK = Path(os.environ.get("AF_REVIEW_WORK", REPO / "builds" / "_work" / "arm-v4-lanes" / "unity-review"))  # logs, cmd channel, captures (untracked)
