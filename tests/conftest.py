"""Shared fixtures: a tiny dataset and a fake Spotify client."""

import pandas as pd
import pytest

from recommender import AUDIO_COLUMNS, build_features, load_dataset

# id, artists, name, popularity, genre, value used for every audio feature
TRACKS = [
    ("pop1", "Ann", "Pop One", 80, "pop", 0.80),
    ("pop1", "Ann", "Pop One", 80, "dance", 0.80),  # same track, second genre
    ("pop2", "Bob;Cat", "Pop Two", 78, "pop", 0.75),
    ("pop2b", "Bob", "Pop Two", 10, "pop", 0.75),  # re-release of pop2
    ("pop3", "Destiny's Child", "Pop Three", 20, "pop", 0.10),
    ("rock1", "Dan", "Rock One", 79, "rock", 0.80),
    ("rnb1", "Eve", "Slow Jam", 50, "r-n-b", 0.50),
]


@pytest.fixture
def dataset_path(tmp_path):
    rows = [
        {"track_id": i, "artists": a, "track_name": n, "popularity": p, "track_genre": g}
        | dict.fromkeys(AUDIO_COLUMNS, value)
        for i, a, n, p, g, value in TRACKS
    ]
    rows.append({"track_id": "broken", "popularity": 0, "track_genre": "pop"} | dict.fromkeys(AUDIO_COLUMNS, 0.0))
    path = tmp_path / "dataset.csv"
    pd.DataFrame(rows).to_csv(path)
    return str(path)


@pytest.fixture
def df(dataset_path):
    return load_dataset(dataset_path)


@pytest.fixture
def features(df):
    return build_features(df)


def track_entry(track_id, name, artist, added_at="2025-01-01T00:00:00Z", field="track"):
    return {"added_at": added_at, field: {"id": track_id, "name": name, "artists": [{"name": artist}]}}


class FakeSpotify:
    """Serves two pages of playlists and playlist tracks."""

    def __init__(self):
        self.pages = {
            "playlists-2": {"items": [{"id": "p2", "name": "Mix"}, {"id": "p3", "name": "Empty"}], "next": None},
            "tracks-2": {"items": [track_entry("rock1", "Rock One", "Dan", field="item")], "next": None},
        }

    def current_user_playlists(self, limit):
        return {"items": [{"id": "p1", "name": "Mix"}, None], "next": "playlists-2"}

    def playlist_items(self, playlist_id, limit, additional_types):
        if playlist_id == "p3":
            return {"items": [], "next": None}
        items = [
            track_entry("pop1", "Pop One", "Ann"),
            track_entry(None, "Local file", "Me"),
            {"added_at": None, "track": None},
        ]
        return {"items": items, "next": "tracks-2"}

    def next(self, page):
        return self.pages[page["next"]]

    def track(self, track_id):
        return {"album": {"images": [{"url": f"https://img.test/large-{track_id}"}, {"url": f"https://img.test/medium-{track_id}"}]}}


@pytest.fixture
def fake_spotify():
    return FakeSpotify()
