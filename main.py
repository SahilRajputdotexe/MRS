"""
Music Recommendation System (MRS)

Analyzes Spotify playlists and generates song recommendations using
content-based filtering with TF-IDF, one-hot encoding, and cosine similarity.

Dataset: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
"""

import argparse
import logging
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import spotipy
import spotipy.util as util
from PIL import Image
from io import BytesIO
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from spotipy.oauth2 import SpotifyClientCredentials

from config import (
    AUDIO_FEATURE_WEIGHT,
    DATASET_PATH,
    DEFAULT_WEIGHT_FACTOR,
    FEATURE_CACHE_PATH,
    POPULARITY_OHE_WEIGHT,
    SPOTIFY_CLIENT_ID,
    SPOTIFY_CLIENT_SECRET,
    SPOTIFY_PLAYLIST_PAGE_SIZE,
    SPOTIFY_REDIRECT_URI,
    SPOTIFY_SCOPE,
    TOP_K_RECOMMENDATIONS,
    VISUALIZATION_COLUMNS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ─── Data Loading ────────────────────────────────────────────────────────────────


def load_and_prepare_data(dataset_path: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load the Spotify dataset and prepare it for feature engineering.

    Returns:
        Tuple of (prepared dataframe, float column names).
    """
    logger.info("Loading dataset from %s", dataset_path)
    spotify_df = pd.read_csv(dataset_path)

    # Drop unnamed index column and duplicates
    if "Unnamed: 0" in spotify_df.columns:
        spotify_df = spotify_df.drop(columns=["Unnamed: 0"])
    spotify_df.drop_duplicates(subset=["track_id"], inplace=True)

    # Parse artist names from string representation
    spotify_df["artists"] = spotify_df["artists"].apply(str)
    spotify_df["artists_upd"] = spotify_df["artists"].apply(
        lambda x: re.findall(r"([^']*)", x)
    )

    for i in range(spotify_df.shape[0]):
        spotify_df["artists_upd"].iloc[i] = spotify_df["artists_upd"].iloc[i][0].split(";")

    # Explode artists and deduplicate by artist+song combo
    spotify_df = spotify_df.explode("artists_upd")
    spotify_df["artists_song"] = spotify_df.apply(
        lambda row: row["artists_upd"] + str(row["track_name"]), axis=1
    )
    spotify_df.drop_duplicates("artists_song", inplace=True)

    # Create popularity buckets (quintiles 0-20)
    spotify_df["popularity_5"] = spotify_df["popularity"].apply(lambda x: int(x / 5))

    float_cols = spotify_df.dtypes[spotify_df.dtypes == "float64"].index.values
    logger.info("Dataset loaded: %d tracks, %d float features", len(spotify_df), len(float_cols))

    return spotify_df, float_cols


# ─── Feature Engineering ─────────────────────────────────────────────────────────


def ohe_prep(df: pd.DataFrame, column: str, new_name: str) -> pd.DataFrame:
    """Create one-hot encoded features of a specific column.

    Args:
        df: Source dataframe.
        column: Column to be one-hot encoded.
        new_name: Prefix for new column names.

    Returns:
        One-hot encoded dataframe.
    """
    tf_df = pd.get_dummies(df[column])
    feature_names = tf_df.columns
    tf_df.columns = [new_name + "|" + str(i) for i in feature_names]
    tf_df.reset_index(drop=True, inplace=True)
    return tf_df


def create_feature_set(df: pd.DataFrame, float_cols: np.ndarray) -> pd.DataFrame:
    """Build the combined feature matrix from genre, popularity, and audio features.

    Combines:
        - TF-IDF vectors of track genres
        - One-hot encoded popularity quintiles (weighted by POPULARITY_OHE_WEIGHT)
        - Min-max scaled audio features (weighted by AUDIO_FEATURE_WEIGHT)

    Returns:
        Feature dataframe with a 'track_id' column for joining.
    """
    # TF-IDF on genre
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(df["track_genre"])
    genre_df = pd.DataFrame(tfidf_matrix.toarray())
    genre_df.columns = ["genre|" + i for i in tfidf.get_feature_names_out()]
    genre_df.reset_index(drop=True, inplace=True)

    # One-hot encoded popularity buckets
    pop_ohe = ohe_prep(df, "popularity_5", "pop") * POPULARITY_OHE_WEIGHT

    # Min-max scaled audio features
    floats = df[float_cols].reset_index(drop=True)
    scaler = MinMaxScaler()
    floats_scaled = pd.DataFrame(
        scaler.fit_transform(floats), columns=floats.columns
    ) * AUDIO_FEATURE_WEIGHT

    final = pd.concat([genre_df, floats_scaled, pop_ohe], axis=1)
    final["track_id"] = df["track_id"].values

    return final


def load_or_build_features(
    dataset_path: str, cache_path: str, force_rebuild: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load feature set from cache, or build from scratch and cache.

    Returns:
        Tuple of (spotify_df, feature_set with 'id' column).
    """
    spotify_df, float_cols = load_and_prepare_data(dataset_path)

    if not force_rebuild and os.path.exists(cache_path):
        cache_mtime = os.path.getmtime(cache_path)
        data_mtime = os.path.getmtime(dataset_path)
        if cache_mtime > data_mtime:
            logger.info("Loading cached features from %s", cache_path)
            feature_set = pd.read_parquet(cache_path)
            return spotify_df, feature_set

    logger.info("Building feature set (this may take a moment)...")
    feature_set = create_feature_set(spotify_df, float_cols)
    feature_set.rename(columns={"track_id": "id"}, inplace=True)

    try:
        feature_set.to_parquet(cache_path, index=False)
        logger.info("Feature set cached to %s", cache_path)
    except Exception as e:
        logger.warning("Could not cache features: %s", e)

    return spotify_df, feature_set


# ─── Spotify Client ──────────────────────────────────────────────────────────────


def get_spotify_client() -> spotipy.Spotify:
    """Authenticate with Spotify and return an authorized client."""
    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        logger.error("Spotify credentials not set. Please configure .env file.")
        sys.exit(1)

    token = util.prompt_for_user_token(
        SPOTIFY_SCOPE,
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET,
        redirect_uri=SPOTIFY_REDIRECT_URI,
    )

    if not token:
        logger.error("Failed to obtain Spotify token.")
        sys.exit(1)

    return spotipy.Spotify(auth=token)


def get_user_playlists(sp: spotipy.Spotify) -> Tuple[dict, dict]:
    """Fetch the current user's playlists.

    Returns:
        Tuple of (name->id mapping, id->cover_url mapping).
    """
    id_name = {}
    list_photo = {}

    try:
        playlists = sp.current_user_playlists()
        for item in playlists["items"]:
            playlist_id = item["uri"].split(":")[2]
            id_name[item["name"]] = playlist_id
            if item["images"]:
                list_photo[playlist_id] = item["images"][0]["url"]
    except spotipy.exceptions.SpotifyException as e:
        logger.error("Failed to fetch playlists: %s", e)
        sys.exit(1)

    return id_name, list_photo


# ─── Playlist Processing ─────────────────────────────────────────────────────────


def fetch_all_playlist_tracks(sp: spotipy.Spotify, playlist_id: str) -> List[dict]:
    """Fetch all tracks from a playlist, handling pagination.

    Spotify returns at most 100 tracks per request. This function
    follows the pagination to retrieve every track.

    Returns:
        List of track item dicts from the Spotify API.
    """
    all_items: List[dict] = []
    results = sp.playlist_tracks(playlist_id, limit=SPOTIFY_PLAYLIST_PAGE_SIZE)

    while True:
        all_items.extend(results["items"])
        if results["next"]:
            results = sp.next(results)
        else:
            break

    logger.info("Fetched %d tracks from playlist %s", len(all_items), playlist_id)
    return all_items


def create_necessary_playlist(
    sp: spotipy.Spotify,
    playlist_name: str,
    id_dic: dict,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Fetch tracks from a Spotify playlist and match them to the dataset.

    Supports playlists with 100+ tracks via pagination.

    Args:
        sp: Authenticated Spotify client.
        playlist_name: Name of the playlist to fetch.
        id_dic: Mapping of playlist names to IDs.
        df: The full Spotify dataset to match tracks against.

    Returns:
        DataFrame of matched playlist tracks sorted by date added.
    """
    if playlist_name not in id_dic:
        logger.error("Playlist '%s' not found. Available: %s", playlist_name, list(id_dic.keys()))
        return pd.DataFrame()

    playlist_data = []
    try:
        items = fetch_all_playlist_tracks(sp, id_dic[playlist_name])
        for item in items:
            track = item.get("track")
            if not track:
                continue
            images = track.get("album", {}).get("images", [])
            playlist_data.append({
                "artists": track["artists"][0]["name"],
                "name": track["name"],
                "id": track["id"],
                "url": images[1]["url"] if len(images) > 1 else (images[0]["url"] if images else ""),
                "date_added": item["added_at"],
            })
    except spotipy.exceptions.SpotifyException as e:
        logger.error("Failed to fetch playlist '%s': %s", playlist_name, e)
        return pd.DataFrame()

    playlist = pd.DataFrame(playlist_data)
    playlist["date_added"] = pd.to_datetime(playlist["date_added"])
    playlist = playlist[playlist["id"].isin(df["track_id"].values)].sort_values(
        "date_added", ascending=True
    )

    logger.info("Playlist '%s': %d tracks matched to dataset", playlist_name, len(playlist))
    return playlist


# ─── Visualization ────────────────────────────────────────────────────────────────


def fetch_image(url: str) -> Image.Image | None:
    """Download a single album cover image. Returns None on failure."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return Image.open(BytesIO(response.content))
    except (requests.RequestException, OSError) as e:
        logger.warning("Failed to load image: %s", e)
        return None


def visualize_songs(df: pd.DataFrame) -> None:
    """Display a grid of album cover images for the given tracks.

    Downloads images in parallel using a thread pool for faster rendering.
    """
    if df.empty:
        logger.warning("No tracks to visualize.")
        return

    urls = df["url"].values
    track_names = df["track_name"].values if "track_name" in df.columns else df.get("name", pd.Series()).values
    columns = VISUALIZATION_COLUMNS
    rows = int(np.ceil(len(urls) / columns))

    # Download all images in parallel
    images: List[Image.Image | None] = [None] * len(urls)
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(fetch_image, url): i for i, url in enumerate(urls)}
        for future in as_completed(futures):
            idx = futures[future]
            images[idx] = future.result()

    fig, axes = plt.subplots(rows, columns, figsize=(15, 3 * rows))

    # Flatten axes for easy indexing
    if rows == 1 and columns == 1:
        axes = [axes]
    elif rows == 1:
        axes = list(axes)
    else:
        axes = axes.flatten()

    for i, img in enumerate(images):
        if img is not None:
            axes[i].imshow(img)
            axes[i].set_xlabel(track_names[i], fontsize=10)
        else:
            axes[i].text(0.5, 0.5, "No Image", ha="center", va="center")
        axes[i].set_xticks([])
        axes[i].set_yticks([])

    # Hide unused subplots
    for j in range(len(urls), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()


# ─── Recommendation Engine ────────────────────────────────────────────────────────


def generate_playlist_feature(
    complete_feature_set: pd.DataFrame,
    playlist_df: pd.DataFrame,
    weight_factor: float,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Generate a weighted feature vector for a playlist.

    Applies temporal weighting so more recently added tracks have higher influence.

    Args:
        complete_feature_set: Full feature matrix with 'id' column.
        playlist_df: Playlist tracks with 'id' and 'date_added' columns.
        weight_factor: Exponential decay base for temporal weighting.

    Returns:
        Tuple of (weighted playlist feature vector, non-playlist feature set).
    """
    in_playlist = complete_feature_set[
        complete_feature_set["id"].isin(playlist_df["id"].values)
    ].merge(playlist_df[["id", "date_added"]], on="id", how="inner")

    not_in_playlist = complete_feature_set[
        ~complete_feature_set["id"].isin(playlist_df["id"].values)
    ]

    if in_playlist.empty:
        logger.warning("No playlist tracks found in feature set.")
        return pd.Series(dtype=float), not_in_playlist

    in_playlist = in_playlist.sort_values("date_added", ascending=False)
    most_recent_date = in_playlist.iloc[0]["date_added"]

    # Calculate months since most recent addition
    in_playlist["months_from_recent"] = in_playlist["date_added"].apply(
        lambda x: int((most_recent_date.to_pydatetime() - x.to_pydatetime()).days / 30)
    )

    # Apply exponential decay weighting
    in_playlist["weight"] = in_playlist["months_from_recent"].apply(
        lambda x: weight_factor ** (-x)
    )

    weighted = in_playlist.copy()
    feature_cols = weighted.columns[:-4]  # Exclude id, date_added, months_from_recent, weight
    weighted[feature_cols] = weighted[feature_cols].mul(weighted["weight"], axis=0)

    return weighted[feature_cols].sum(axis=0), not_in_playlist


def fetch_track_image_url(sp: spotipy.Spotify, track_id: str) -> str:
    """Fetch the album cover URL for a single track."""
    try:
        track_info = sp.track(track_id)
        images = track_info.get("album", {}).get("images", [])
        if len(images) > 1:
            return images[1]["url"]
        return images[0]["url"] if images else ""
    except spotipy.exceptions.SpotifyException:
        return ""


def generate_playlist_recommendations(
    sp: spotipy.Spotify,
    df: pd.DataFrame,
    features: pd.Series,
    nonplaylist_features: pd.DataFrame,
    top_k: int = TOP_K_RECOMMENDATIONS,
) -> pd.DataFrame:
    """Generate top-K song recommendations based on cosine similarity.

    Fetches album cover URLs in parallel using a thread pool.

    Args:
        sp: Authenticated Spotify client.
        df: Full Spotify dataset.
        features: Weighted playlist feature vector.
        nonplaylist_features: Feature set of tracks not in the playlist.
        top_k: Number of recommendations to return.

    Returns:
        DataFrame of recommended tracks with similarity scores and album art URLs.
    """
    non_playlist_df = df[df["track_id"].isin(nonplaylist_features["id"].values)].copy()
    non_playlist_df["sim"] = cosine_similarity(
        nonplaylist_features.drop("id", axis=1).values,
        features.values.reshape(1, -1),
    )[:, 0]

    non_playlist_df = non_playlist_df.drop_duplicates("track_id")
    top_recommendations = non_playlist_df.sort_values("sim", ascending=False).head(top_k)

    # Fetch album cover URLs in parallel
    track_ids = top_recommendations["track_id"].tolist()
    urls = [""] * len(track_ids)
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(fetch_track_image_url, sp, tid): i
            for i, tid in enumerate(track_ids)
        }
        for future in as_completed(futures):
            idx = futures[future]
            urls[idx] = future.result()

    top_recommendations = top_recommendations.copy()
    top_recommendations["url"] = urls

    logger.info("Generated %d recommendations", len(top_recommendations))
    return top_recommendations


# ─── CLI ──────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="MRS - Music Recommendation System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "playlists",
        nargs="*",
        help="Playlist name(s) to generate recommendations for",
    )
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=TOP_K_RECOMMENDATIONS,
        help="Number of recommendations to generate",
    )
    parser.add_argument(
        "-w", "--weight-factor",
        type=float,
        default=DEFAULT_WEIGHT_FACTOR,
        help="Temporal decay weight factor (higher = more recency bias)",
    )
    parser.add_argument(
        "--pop-weight",
        type=float,
        default=POPULARITY_OHE_WEIGHT,
        help="Weight for popularity features",
    )
    parser.add_argument(
        "--audio-weight",
        type=float,
        default=AUDIO_FEATURE_WEIGHT,
        help="Weight for audio features",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Skip album art visualization",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Force rebuild of the feature cache",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point for the Music Recommendation System."""
    args = parse_args()

    # Load data and features (with caching)
    spotify_df, feature_set = load_or_build_features(
        DATASET_PATH, FEATURE_CACHE_PATH, force_rebuild=args.rebuild_cache
    )

    # Authenticate with Spotify
    sp = get_spotify_client()

    # Fetch user playlists
    id_name, list_photo = get_user_playlists(sp)
    logger.info("Found playlists: %s", list(id_name.keys()))

    # Get playlist names from CLI args or prompt user
    if args.playlists:
        playlist_names = args.playlists
    else:
        print("\nAvailable playlists:")
        for name in id_name:
            print(f"  - {name}")
        playlist_input = input("\nEnter playlist name(s) separated by commas: ")
        playlist_names = [name.strip() for name in playlist_input.split(",")]

    # Process each playlist
    for playlist_name in playlist_names:
        logger.info("Processing playlist: '%s'", playlist_name)

        playlist = create_necessary_playlist(sp, playlist_name, id_name, spotify_df)
        if playlist.empty:
            logger.warning("Skipping empty playlist: '%s'", playlist_name)
            continue

        playlist_vector, nonplaylist_vector = generate_playlist_feature(
            feature_set, playlist, args.weight_factor
        )

        recommendations = generate_playlist_recommendations(
            sp, spotify_df, playlist_vector, nonplaylist_vector, top_k=args.top_k
        )

        print(f"\n--- Recommendations based on '{playlist_name}' ---")
        for _, row in recommendations[["track_name", "artists", "sim"]].iterrows():
            print(f"  {row['track_name']} by {row['artists']} (similarity: {row['sim']:.4f})")

        if not args.no_viz:
            visualize_songs(recommendations)


if __name__ == "__main__":
    main()
