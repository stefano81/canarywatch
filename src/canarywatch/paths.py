import os

# Load .env BEFORE reading the OUTLIERS_* variables: paths are captured at
# import time, which is earlier than any load_dotenv() call in the CLI
# entry points, so a direct `uv run canary-experiment ...` must find it
# here. Real environment variables take precedence over .env values
# (python-dotenv default), so cluster jobs that export variables via
# scripts/env.sh are never overridden.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - python-dotenv is a core dependency
    pass

# All paths can be overridden via environment variables so that the code
# runs outside the original cluster layout (see README).
CACHE_PATH = os.environ.get("OUTLIERS_CACHE_PATH", "./cache")
DST_IMG_PATH = os.environ.get("OUTLIERS_IMG_PATH", os.path.join(CACHE_PATH, "imgs"))
DST_CSV_PATH = os.environ.get("OUTLIERS_CSV_PATH", os.path.join(CACHE_PATH, "csvs"))
