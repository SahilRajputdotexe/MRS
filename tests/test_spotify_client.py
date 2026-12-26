from urllib.parse import parse_qs, urlparse

import pytest
import spotipy

import spotify_client
from spotify_client import (
    MissingCredentialsError,
    create_auth_manager,
    get_album_art,
    get_playlist_tracks,
    get_user_playlists,
)


def test_playlists_are_paginated_and_uniquely_named(fake_spotify):
    assert get_user_playlists(fake_spotify) == {"Mix": "p1", "Mix (2)": "p2", "Empty": "p3"}


def test_tracks_are_paginated_and_unusable_entries_skipped(fake_spotify):
    tracks = get_playlist_tracks(fake_spotify, "p1")
    assert tracks["id"].tolist() == ["pop1", "rock1"]
    assert tracks["date_added"].notna().all()


def test_empty_playlist(fake_spotify):
    assert get_playlist_tracks(fake_spotify, "p3").empty


def test_album_art_keeps_order_and_survives_errors(fake_spotify, monkeypatch):
    original = fake_spotify.track

    def track(track_id):
        if track_id == "bad":
            raise spotipy.SpotifyException(404, -1, "not found")
        return original(track_id)

    monkeypatch.setattr(fake_spotify, "track", track)
    assert get_album_art(fake_spotify, ["a", "bad", "b"]) == [
        "https://img.test/medium-a",
        "",
        "https://img.test/medium-b",
    ]


def test_login_requests_playlist_access(monkeypatch):
    monkeypatch.setattr(spotify_client, "SPOTIFY_CLIENT_ID", "id")
    monkeypatch.setattr(spotify_client, "SPOTIFY_CLIENT_SECRET", "secret")
    query = parse_qs(urlparse(create_auth_manager().get_authorize_url()).query)
    assert "playlist-read-private" in query["scope"][0].split()


def test_missing_credentials(monkeypatch):
    monkeypatch.setattr(spotify_client, "SPOTIFY_CLIENT_ID", "")
    with pytest.raises(MissingCredentialsError):
        create_auth_manager()
