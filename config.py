"""Configuration constants for the Music Recommendation System."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Spotify API credentials (loaded from environment variables)
SPOTIFY_CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = os.environ.get("SPOTIFY_CLIENT_SECRET", "")
# The CLI and the web UI finish the login in different places, so each has its
# own redirect URI. Both must be registered in the Spotify developer dashboard.
SPOTIFY_REDIRECT_URI = os.environ.get("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8881/")
SPOTIFY_WEB_REDIRECT_URI = os.environ.get("SPOTIFY_WEB_REDIRECT_URI", "http://127.0.0.1:8501/")
SPOTIFY_SCOPE = "playlist-read-private playlist-read-collaborative"
SPOTIFY_PAGE_SIZE = 50

# Dataset
DATASET_PATH = os.environ.get("MRS_DATASET_PATH", str(Path(__file__).resolve().parent / "dataset.csv"))

# Feature weights, relative to genre (which has weight 1)
POPULARITY_WEIGHT = 0.15
AUDIO_FEATURE_WEIGHT = 0.2

# Popularity (0-100) is grouped into buckets this wide
POPULARITY_BUCKET_SIZE = 5

# Recommendation settings
TOP_K_RECOMMENDATIONS = 25
GRID_COLUMNS = 5

# A track added N months before the newest one is weighted by factor ** -N
DEFAULT_WEIGHT_FACTOR = 1.06

# Parallel downloads
MAX_WORKERS = 10
