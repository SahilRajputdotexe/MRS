"""Configuration constants for the Music Recommendation System."""

import os
from dotenv import load_dotenv

load_dotenv()

# Spotify API credentials (loaded from environment variables)
SPOTIFY_CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = os.environ.get("SPOTIFY_CLIENT_SECRET", "")
SPOTIFY_REDIRECT_URI = os.environ.get("SPOTIFY_REDIRECT_URI", "https://localhost:8881/")
SPOTIFY_SCOPE = "user-library-read"

# Dataset
DATASET_PATH = os.environ.get(
    "MRS_DATASET_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.csv"),
)

# Feature cache (parquet format for fast reload)
FEATURE_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_cache.parquet")

# Feature engineering weights
GENRE_WEIGHT = 1.0
POPULARITY_OHE_WEIGHT = 0.15
AUDIO_FEATURE_WEIGHT = 0.2

# Recommendation settings
TOP_K_RECOMMENDATIONS = 25
VISUALIZATION_COLUMNS = 5

# Temporal weighting defaults
DEFAULT_WEIGHT_FACTOR = 1.06

# Spotify API pagination
SPOTIFY_PLAYLIST_PAGE_SIZE = 100
