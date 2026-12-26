"""Command line interface of the Music Recommendation System.

Dataset: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
"""

import argparse
import logging
import sys

import requests
import spotipy

from config import (
    AUDIO_FEATURE_WEIGHT,
    DATASET_PATH,
    DEFAULT_WEIGHT_FACTOR,
    POPULARITY_WEIGHT,
    TOP_K_RECOMMENDATIONS,
)
from recommender import build_features, load_dataset, recommend
from spotify_client import (
    MissingCredentialsError,
    create_auth_manager,
    get_album_art,
    get_playlist_tracks,
    get_user_playlists,
)

logger = logging.getLogger(__name__)


def positive_int(value: str) -> int:
    """Parse an integer of at least 1."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def recency_factor(value: str) -> float:
    """Parse a recency factor of at least 1."""
    number = float(value)
    if not 1 <= number < float("inf"):
        raise argparse.ArgumentTypeError("must be a number of at least 1")
    return number


def feature_weight(value: str) -> float:
    """Parse a feature weight of at least 0."""
    number = float(value)
    if not 0 <= number < float("inf"):
        raise argparse.ArgumentTypeError("must be a number of at least 0")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Recommend songs based on your Spotify playlists.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("playlists", nargs="*", help="playlist names; asks for them if omitted")
    parser.add_argument(
        "-k", "--top-k", type=positive_int, default=TOP_K_RECOMMENDATIONS, help="number of recommendations"
    )
    parser.add_argument(
        "-w",
        "--weight-factor",
        type=recency_factor,
        default=DEFAULT_WEIGHT_FACTOR,
        help="recency bias; 1 disables it",
    )
    parser.add_argument(
        "--pop-weight", type=feature_weight, default=POPULARITY_WEIGHT, help="popularity weight relative to genre"
    )
    parser.add_argument(
        "--audio-weight",
        type=feature_weight,
        default=AUDIO_FEATURE_WEIGHT,
        help="audio feature weight relative to genre",
    )
    parser.add_argument("--no-viz", action="store_true", help="skip the album art window")
    return parser.parse_args(argv)


def ask_for_playlists(available: list[str]) -> list[str]:
    """List the playlists and let the user pick some."""
    print("\nAvailable playlists:")
    for name in available:
        print(f"  - {name}")
    answer = input("\nEnter playlist name(s) separated by commas: ")
    return [name.strip() for name in answer.split(",") if name.strip()]


def run(args: argparse.Namespace) -> int:
    """Print recommendations for each playlist. Returns the exit code."""
    sp = spotipy.Spotify(auth_manager=create_auth_manager())
    playlists = get_user_playlists(sp)
    names = args.playlists or ask_for_playlists(list(playlists))

    df = load_dataset(DATASET_PATH)
    features = build_features(df)

    exit_code = 0
    for name in names:
        if name not in playlists:
            logger.error("Playlist '%s' not found. Available: %s", name, ", ".join(playlists))
            exit_code = 1
            continue
        recommendations = recommend(
            df,
            features,
            get_playlist_tracks(sp, playlists[name]),
            top_k=args.top_k,
            weight_factor=args.weight_factor,
            popularity_weight=args.pop_weight,
            audio_weight=args.audio_weight,
        )
        if recommendations.empty:
            logger.warning("No track of '%s' is in the dataset.", name)
            continue

        print(f"\n--- Recommendations based on '{name}' ---")
        for song in recommendations.itertuples():
            print(f"  {song.track_name} by {song.artists.replace(';', ', ')} (similarity: {song.sim:.4f})")

        if not args.no_viz:
            from visualization import show_songs  # slow import, only needed here

            urls = get_album_art(sp, recommendations["track_id"].tolist())
            show_songs(recommendations["track_name"].tolist(), urls)
    return exit_code


def main() -> int:
    """Run the CLI and turn expected failures into readable messages."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    try:
        return run(args)
    except FileNotFoundError:
        logger.error("Dataset not found at %s. See the README for the download link.", DATASET_PATH)
    except MissingCredentialsError as e:
        logger.error("%s", e)
    except (spotipy.SpotifyException, spotipy.SpotifyOauthError, requests.RequestException) as e:
        logger.error("Spotify request failed: %s", e)
    return 1


if __name__ == "__main__":
    sys.exit(main())
