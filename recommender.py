"""Recommendation engine: dataset loading, feature building and ranking.

Nothing in this module talks to Spotify or draws anything.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from config import (
    AUDIO_FEATURE_WEIGHT,
    DEFAULT_WEIGHT_FACTOR,
    POPULARITY_BUCKET_SIZE,
    POPULARITY_WEIGHT,
    TOP_K_RECOMMENDATIONS,
)

logger = logging.getLogger(__name__)

AUDIO_COLUMNS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]


def song_keys(artists: pd.Series, names: pd.Series) -> pd.Series:
    """Identify a song by lead artist and title, so re-releases compare equal."""
    lead_artist = artists.astype(str).str.split(";").str[0]
    return (lead_artist + "|" + names.astype(str)).str.lower()


def load_dataset(path: str) -> pd.DataFrame:
    """Load the dataset with one row per track.

    The CSV repeats a track once for each of its genres. Those rows are merged
    and their genres joined with spaces.
    """
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path).dropna(subset=["track_id", "artists", "track_name", "track_genre"])
    genres = df.drop_duplicates(["track_id", "track_genre"]).groupby("track_id")["track_genre"].agg(" ".join)

    df = df.drop(columns=["Unnamed: 0"], errors="ignore").drop_duplicates("track_id").reset_index(drop=True)
    df["track_genre"] = df["track_id"].map(genres)
    df["song_key"] = song_keys(df["artists"], df["track_name"])
    logger.info("Dataset loaded: %d tracks", len(df))
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the unweighted feature matrix, indexed by track ID.

    Columns are prefixed by group: ``genre|``, ``audio|`` and ``pop|``.
    """
    # The default token pattern drops one-letter words, which erases "r-n-b".
    tfidf = TfidfVectorizer(token_pattern=r"\w+")
    genre = pd.DataFrame(
        tfidf.fit_transform(df["track_genre"]).toarray(),
        columns=[f"genre|{name}" for name in tfidf.get_feature_names_out()],
    )
    audio = pd.DataFrame(
        MinMaxScaler().fit_transform(df[AUDIO_COLUMNS]),
        columns=[f"audio|{name}" for name in AUDIO_COLUMNS],
    )
    buckets = (df["popularity"] // POPULARITY_BUCKET_SIZE).reset_index(drop=True)
    popularity = pd.get_dummies(buckets, prefix="pop", prefix_sep="|", dtype=float)

    features = pd.concat([genre, audio, popularity], axis=1)
    features.index = pd.Index(df["track_id"], name="track_id")
    return features


def recency_weights(dates: pd.Series, weight_factor: float) -> pd.Series:
    """Weight each date by ``weight_factor ** -months`` before the newest one.

    Missing dates count as the oldest known date.
    """
    if dates.isna().all():
        return pd.Series(1.0, index=dates.index)
    age = dates.max() - dates.fillna(dates.min())
    return weight_factor ** -(age.dt.days // 30).astype(float)


def recommend(
    df: pd.DataFrame,
    features: pd.DataFrame,
    playlist: pd.DataFrame,
    *,
    top_k: int = TOP_K_RECOMMENDATIONS,
    weight_factor: float = DEFAULT_WEIGHT_FACTOR,
    popularity_weight: float = POPULARITY_WEIGHT,
    audio_weight: float = AUDIO_FEATURE_WEIGHT,
) -> pd.DataFrame:
    """Return the ``top_k`` songs most similar to a playlist.

    Args:
        df: Dataset from :func:`load_dataset`.
        features: Matrix from :func:`build_features` for the same dataset.
        playlist: Tracks with ``id``, ``artists``, ``name`` and ``date_added``.
        top_k: Number of songs to return.
        weight_factor: Recency bias; 1 treats all playlist tracks equally.
        popularity_weight: Popularity weight relative to genre.
        audio_weight: Audio feature weight relative to genre.

    Returns:
        Dataset rows with a ``sim`` column, best match first. Empty when no
        playlist track is in the dataset.
    """
    known = playlist[playlist["id"].isin(features.index)]
    if known.empty:
        return df.head(0).assign(sim=pd.Series(dtype=float))

    group_weights = {"genre": 1.0, "audio": audio_weight, "pop": popularity_weight}
    column_weights = np.array([group_weights[column.split("|")[0]] for column in features.columns])
    matrix = features.to_numpy() * column_weights

    rows = features.index.get_indexer(known["id"])
    profile = recency_weights(known["date_added"], weight_factor).to_numpy() @ matrix[rows]

    ranked = df.assign(sim=cosine_similarity(matrix, profile.reshape(1, -1))[:, 0])
    owned_keys = set(song_keys(playlist["artists"], playlist["name"])) | set(df["song_key"].iloc[rows])
    is_new = ~(ranked["track_id"].isin(playlist["id"]) | ranked["song_key"].isin(owned_keys))
    return (
        ranked[is_new]
        .sort_values("sim", ascending=False, kind="stable")
        .drop_duplicates("song_key")
        .head(top_k)
        .reset_index(drop=True)
    )
