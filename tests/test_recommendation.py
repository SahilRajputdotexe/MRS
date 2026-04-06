"""Tests for the MRS recommendation engine."""

import numpy as np
import pandas as pd
import pytest

from main import (
    create_feature_set,
    generate_playlist_feature,
    ohe_prep,
)


@pytest.fixture
def sample_tracks():
    """Minimal dataset that mirrors the real Spotify CSV structure."""
    return pd.DataFrame(
        {
            "track_id": ["t1", "t2", "t3", "t4", "t5"],
            "artists": ["Artist A", "Artist B", "Artist A", "Artist C", "Artist D"],
            "track_name": ["Song 1", "Song 2", "Song 3", "Song 4", "Song 5"],
            "track_genre": ["pop", "rock", "pop", "jazz", "rock"],
            "popularity": [80, 45, 60, 30, 90],
            "popularity_5": [16, 9, 12, 6, 18],
            "danceability": [0.8, 0.5, 0.7, 0.3, 0.9],
            "energy": [0.6, 0.9, 0.5, 0.4, 0.95],
            "loudness": [-5.0, -3.0, -7.0, -10.0, -2.0],
            "speechiness": [0.05, 0.1, 0.04, 0.03, 0.06],
            "acousticness": [0.2, 0.1, 0.3, 0.8, 0.05],
            "instrumentalness": [0.0, 0.01, 0.0, 0.5, 0.0],
            "liveness": [0.1, 0.15, 0.08, 0.12, 0.2],
            "valence": [0.7, 0.4, 0.6, 0.2, 0.85],
            "tempo": [120.0, 140.0, 110.0, 90.0, 150.0],
        }
    )


@pytest.fixture
def float_cols(sample_tracks):
    """Return the float64 column names from the sample dataset."""
    return sample_tracks.dtypes[sample_tracks.dtypes == "float64"].index.values


@pytest.fixture
def feature_set(sample_tracks, float_cols):
    """Pre-built feature set from sample data."""
    fs = create_feature_set(sample_tracks, float_cols)
    fs.rename(columns={"track_id": "id"}, inplace=True)
    return fs


@pytest.fixture
def sample_playlist():
    """A small playlist referencing tracks from sample_tracks."""
    return pd.DataFrame(
        {
            "id": ["t1", "t3"],
            "name": ["Song 1", "Song 3"],
            "date_added": pd.to_datetime(["2025-01-15", "2025-03-20"]),
        }
    )


# ─── ohe_prep ───────────────────────────────────────────────────────────────────


class TestOhePrep:
    def test_returns_correct_columns(self, sample_tracks):
        result = ohe_prep(sample_tracks, "popularity_5", "pop")
        assert all(col.startswith("pop|") for col in result.columns)

    def test_values_are_binary(self, sample_tracks):
        result = ohe_prep(sample_tracks, "popularity_5", "pop")
        assert set(result.values.flatten()).issubset({0, 1, True, False})

    def test_row_count_matches(self, sample_tracks):
        result = ohe_prep(sample_tracks, "popularity_5", "pop")
        assert len(result) == len(sample_tracks)


# ─── create_feature_set ─────────────────────────────────────────────────────────


class TestCreateFeatureSet:
    def test_output_has_track_id(self, sample_tracks, float_cols):
        result = create_feature_set(sample_tracks, float_cols)
        assert "track_id" in result.columns

    def test_output_row_count(self, sample_tracks, float_cols):
        result = create_feature_set(sample_tracks, float_cols)
        assert len(result) == len(sample_tracks)

    def test_genre_columns_present(self, sample_tracks, float_cols):
        result = create_feature_set(sample_tracks, float_cols)
        genre_cols = [c for c in result.columns if c.startswith("genre|")]
        assert len(genre_cols) > 0

    def test_pop_columns_present(self, sample_tracks, float_cols):
        result = create_feature_set(sample_tracks, float_cols)
        pop_cols = [c for c in result.columns if c.startswith("pop|")]
        assert len(pop_cols) > 0

    def test_float_features_scaled(self, sample_tracks, float_cols):
        result = create_feature_set(sample_tracks, float_cols)
        for col in float_cols:
            if col in result.columns:
                assert result[col].max() <= 0.2 + 1e-9  # AUDIO_FEATURE_WEIGHT

    def test_no_nan_values(self, sample_tracks, float_cols):
        result = create_feature_set(sample_tracks, float_cols)
        assert not result.drop(columns=["track_id"]).isna().any().any()


# ─── generate_playlist_feature ───────────────────────────────────────────────────


class TestGeneratePlaylistFeature:
    def test_returns_series_and_dataframe(self, feature_set, sample_playlist):
        vector, non_playlist = generate_playlist_feature(feature_set, sample_playlist, 1.06)
        assert isinstance(vector, pd.Series)
        assert isinstance(non_playlist, pd.DataFrame)

    def test_non_playlist_excludes_playlist_tracks(self, feature_set, sample_playlist):
        _, non_playlist = generate_playlist_feature(feature_set, sample_playlist, 1.06)
        overlap = set(non_playlist["id"]) & set(sample_playlist["id"])
        assert len(overlap) == 0

    def test_non_playlist_has_remaining_tracks(self, feature_set, sample_playlist):
        _, non_playlist = generate_playlist_feature(feature_set, sample_playlist, 1.06)
        expected_count = len(feature_set) - len(sample_playlist)
        assert len(non_playlist) == expected_count

    def test_vector_is_numeric(self, feature_set, sample_playlist):
        vector, _ = generate_playlist_feature(feature_set, sample_playlist, 1.06)
        assert vector.dtype in [np.float64, np.float32, float]

    def test_higher_weight_factor_increases_recency_bias(self, feature_set, sample_playlist):
        v_low, _ = generate_playlist_feature(feature_set, sample_playlist, 1.01)
        v_high, _ = generate_playlist_feature(feature_set, sample_playlist, 1.20)
        # Vectors should differ when weight factor changes
        assert not np.allclose(v_low.values, v_high.values)

    def test_empty_playlist_returns_empty_series(self, feature_set):
        empty_playlist = pd.DataFrame({"id": pd.Series([], dtype="str"), "date_added": pd.Series([], dtype="datetime64[ns]")})
        vector, _ = generate_playlist_feature(feature_set, empty_playlist, 1.06)
        assert vector.empty
