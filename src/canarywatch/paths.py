import os

# All paths can be overridden via environment variables so that the code
# runs outside the original cluster layout (see README).
CACHE_PATH = os.environ.get("OUTLIERS_CACHE_PATH", "./cache")
DST_IMG_PATH = os.environ.get("OUTLIERS_IMG_PATH", os.path.join(CACHE_PATH, "imgs"))
DST_CSV_PATH = os.environ.get("OUTLIERS_CSV_PATH", os.path.join(CACHE_PATH, "csvs"))
