"""Spotify access: login, playlists and album art."""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd
import requests
import spotipy
from spotipy.oauth2 import SpotifyOAuth

from config import (
    MAX_WORKERS,
    SPOTIFY_CLIENT_ID,
    SPOTIFY_CLIENT_SECRET,
    SPOTIFY_PAGE_SIZE,
    SPOTIFY_REDIRECT_URI,
    SPOTIFY_SCOPE,
)

logger = logging.getLogger(__name__)

PLAYLIST_COLUMNS = ["id", "name", "artists", "date_added"]


class MissingCredentialsError(RuntimeError):
    """The Spotify client ID or secret is not configured."""


def create_auth_manager(redirect_uri: str = SPOTIFY_REDIRECT_URI, **kwargs: Any) -> SpotifyOAuth:
    """Create the OAuth manager. Extra arguments go to ``SpotifyOAuth``."""
    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        raise MissingCredentialsError("Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in your .env file.")
    return SpotifyOAuth(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET,
        redirect_uri=redirect_uri,
        scope=SPOTIFY_SCOPE,
        **kwargs,
    )


def _all_items(sp: spotipy.Spotify, page: dict | None) -> list[dict]:
    """Collect the items of every page, starting from the first."""
    items: list[dict] = []
    while page:
        items.extend(item for item in page["items"] if item)
        page = sp.next(page) if page.get("next") else None
    return items


def get_user_playlists(sp: spotipy.Spotify) -> dict[str, str]:
    """Return the user's playlists as name -> ID.

    Repeated names get a numbered suffix so that each stays selectable.
    """
    playlists: dict[str, str] = {}
    for item in _all_items(sp, sp.current_user_playlists(limit=SPOTIFY_PAGE_SIZE)):
        name, number = item["name"], 2
        while name in playlists:
            name = f"{item['name']} ({number})"
            number += 1
        playlists[name] = item["id"]
    return playlists


def get_playlist_tracks(sp: spotipy.Spotify, playlist_id: str) -> pd.DataFrame:
    """Return every track of a playlist, skipping local files and episodes."""
    first_page = sp.playlist_items(playlist_id, limit=SPOTIFY_PAGE_SIZE, additional_types=("track",))
    rows = []
    for entry in _all_items(sp, first_page):
        # Spotify has used both field names for the track object.
        track = entry.get("item") or entry.get("track")
        if not isinstance(track, dict) or not track.get("id") or not track.get("artists"):
            continue
        rows.append((track["id"], track["name"], track["artists"][0]["name"], entry.get("added_at")))
    tracks = pd.DataFrame(rows, columns=PLAYLIST_COLUMNS)
    tracks["date_added"] = pd.to_datetime(tracks["date_added"], utc=True)
    return tracks


def _album_art_url(sp: spotipy.Spotify, track_id: str) -> str:
    """Return a medium-sized cover URL, or an empty string if unavailable."""
    try:
        images = sp.track(track_id)["album"]["images"]
    except (spotipy.SpotifyException, requests.RequestException) as e:
        logger.warning("No album art for track %s: %s", track_id, e)
        return ""
    return images[min(1, len(images) - 1)]["url"] if images else ""


def get_album_art(sp: spotipy.Spotify, track_ids: list[str]) -> list[str]:
    """Fetch cover URLs in parallel, in the order of ``track_ids``."""
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        return list(executor.map(lambda track_id: _album_art_url(sp, track_id), track_ids))
