import pandas as pd
import pytest

from recommender import recency_weights, recommend


def playlist(*tracks):
    frame = pd.DataFrame(tracks, columns=["id", "artists", "name", "date_added"])
    return frame.assign(date_added=pd.to_datetime(frame["date_added"], utc=True))


POP_PLAYLIST = playlist(("pop1", "Ann", "Pop One", "2025-01-01"))


def test_load_merges_genres_and_drops_incomplete_rows(df):
    assert df["track_id"].is_unique
    assert "broken" not in set(df["track_id"])
    assert df.set_index("track_id").loc["pop1", "track_genre"] == "pop dance"


def test_every_track_has_genre_features(features):
    genre = features.filter(like="genre|")
    assert (genre.sum(axis=1) > 0).all()  # includes "r-n-b", made of one-letter words
    assert not features.isna().any().any()


def test_recency_weights():
    dates = pd.Series(pd.to_datetime(["2025-03-02", "2025-01-01", None], utc=True))
    assert recency_weights(dates, 2.0).tolist() == [1.0, 0.25, 0.25]
    assert recency_weights(dates.iloc[2:], 2.0).tolist() == [1.0]


def test_same_genre_ranks_first(df, features):
    result = recommend(df, features, POP_PLAYLIST)
    assert result["track_id"].iloc[0] == "pop2"
    assert result["sim"].is_monotonic_decreasing


def test_excludes_owned_songs_and_rereleases(df, features):
    # The playlist holds the re-release, so neither version should come back.
    result = recommend(df, features, playlist(("pop2b", "Bob", "Pop Two", "2025-01-01")))
    assert not {"pop2", "pop2b"} & set(result["track_id"])


def test_excludes_owned_songs_missing_from_dataset(df, features):
    owned = playlist(("pop1", "Ann", "Pop One", "2025-01-01"), ("unknown", "Bob", "Pop Two", "2025-01-01"))
    assert not {"pop2", "pop2b"} & set(recommend(df, features, owned)["track_id"])


def test_recommends_each_song_once(df, features):
    assert recommend(df, features, POP_PLAYLIST)["song_key"].is_unique


def test_top_k(df, features):
    assert len(recommend(df, features, POP_PLAYLIST, top_k=2)) == 2


@pytest.mark.parametrize("setting", ["popularity_weight", "audio_weight"])
def test_feature_weights_change_scores(df, features, setting):
    low = recommend(df, features, POP_PLAYLIST, **{setting: 0.0}).set_index("track_id")["sim"]
    high = recommend(df, features, POP_PLAYLIST, **{setting: 1.0}).set_index("track_id")["sim"]
    assert low["rock1"] != pytest.approx(high["rock1"])


def test_recency_bias_favours_newer_tracks(df, features):
    mixed = playlist(("pop1", "Ann", "Pop One", "2020-01-01"), ("rock1", "Dan", "Rock One", "2025-01-01"))
    flat = recommend(df, features, mixed, weight_factor=1.0).set_index("track_id")["sim"]
    biased = recommend(df, features, mixed, weight_factor=1.3).set_index("track_id")["sim"]
    assert biased["pop2"] < flat["pop2"]


@pytest.mark.parametrize("tracks", [(), (("unknown", "X", "Y", "2025-01-01"),)])
def test_no_known_tracks_gives_empty_result(df, features, tracks):
    result = recommend(df, features, playlist(*tracks))
    assert result.empty
    assert "sim" in result
