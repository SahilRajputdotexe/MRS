"""Streamlit web UI. Run with: streamlit run app.py"""

import secrets
import time
from typing import Any

import pandas as pd
import requests
import spotipy
import streamlit as st
from spotipy.cache_handler import MemoryCacheHandler

from config import (
    AUDIO_FEATURE_WEIGHT,
    DATASET_PATH,
    DEFAULT_WEIGHT_FACTOR,
    GRID_COLUMNS,
    POPULARITY_WEIGHT,
    SPOTIFY_WEB_REDIRECT_URI,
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

LOGIN_TIMEOUT_SECONDS = 600
SPOTIFY_ERRORS = (spotipy.SpotifyException, spotipy.SpotifyOauthError, requests.RequestException)


@st.cache_resource(show_spinner="Loading dataset and building features...")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the dataset once for all sessions. Callers must not modify it."""
    df = load_dataset(DATASET_PATH)
    return df, build_features(df)


@st.cache_resource
def pending_logins() -> dict[str, float]:
    """Login states issued by this server, with their time of issue.

    Shared between sessions because Spotify's redirect starts a new one.
    """
    return {}


def finish_login() -> None:
    """Exchange the code from Spotify's redirect for a token."""
    params = st.query_params.to_dict()
    st.query_params.clear()
    issued = pending_logins().pop(params.get("state", ""), 0.0)
    if time.time() - issued > LOGIN_TIMEOUT_SECONDS:
        st.error("This login link has expired. Please connect again.")
        return
    if "code" not in params:
        st.error("Spotify login was cancelled.")
        return
    # The token stays in this session, so visitors never share an account.
    auth = create_auth_manager(SPOTIFY_WEB_REDIRECT_URI, cache_handler=MemoryCacheHandler())
    try:
        auth.get_access_token(params["code"], as_dict=False, check_cache=False)
        client = spotipy.Spotify(auth_manager=auth)
        st.session_state.playlists = get_user_playlists(client)
        st.session_state.sp = client
    except SPOTIFY_ERRORS as e:
        st.error(f"Spotify login failed: {e}")


def show_login() -> None:
    """Show the button that leads to Spotify's login page."""
    logins = pending_logins()
    now = time.time()
    for state, issued in list(logins.items()):
        if now - issued > LOGIN_TIMEOUT_SECONDS:
            logins.pop(state, None)
    if st.session_state.get("login_state") not in logins:
        st.session_state.login_state = secrets.token_urlsafe(24)
        logins[st.session_state.login_state] = now

    auth = create_auth_manager(SPOTIFY_WEB_REDIRECT_URI, cache_handler=MemoryCacheHandler())
    st.info("Connect your Spotify account to get started.")
    st.link_button("Connect to Spotify", auth.get_authorize_url(state=st.session_state.login_state), type="primary")


def show_settings() -> dict[str, Any]:
    """Draw the sidebar and return the arguments for ``recommend``."""
    with st.sidebar:
        st.header("Settings")
        return {
            "top_k": st.slider("Number of recommendations", 5, 50, TOP_K_RECOMMENDATIONS, 5),
            "weight_factor": st.slider(
                "Recency bias", 1.0, 1.3, DEFAULT_WEIGHT_FACTOR, 0.01, help="1 treats all playlist songs equally."
            ),
            "popularity_weight": st.slider("Popularity weight", 0.0, 1.0, POPULARITY_WEIGHT, 0.05),
            "audio_weight": st.slider("Audio feature weight", 0.0, 1.0, AUDIO_FEATURE_WEIGHT, 0.05),
        }


def show_results(results: pd.DataFrame) -> None:
    """Draw the recommendations as a cover grid and a table."""
    for start in range(0, len(results), GRID_COLUMNS):
        songs = results.iloc[start : start + GRID_COLUMNS].itertuples()
        for column, song in zip(st.columns(GRID_COLUMNS), songs, strict=False):
            with column:
                if song.url:
                    st.image(song.url, width="stretch")
                st.text(song.track_name)
                st.caption(song.artists.replace(";", ", "))
                st.progress(min(max(song.sim, 0.0), 1.0), text=f"Match: {song.sim:.1%}")
    with st.expander("View full results table"):
        st.dataframe(results[["track_name", "artists", "track_genre", "popularity", "sim"]], width="stretch")


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="MRS - Music Recommendations", page_icon="🎵", layout="wide")
    st.title("Music Recommendation System")
    st.markdown("Get song recommendations based on your Spotify playlists.")
    settings = show_settings()

    try:
        if "state" in st.query_params:
            finish_login()
        if "sp" not in st.session_state:
            show_login()
            return
    except MissingCredentialsError as e:
        st.error(str(e))
        return

    try:
        df, features = load_data()
    except FileNotFoundError:
        st.error(f"Dataset not found at {DATASET_PATH}. See the README for the download link.")
        return

    playlists = st.session_state.playlists
    if not playlists:
        st.warning("No playlists found in your Spotify account.")
        return
    selected = st.selectbox("Playlist", list(playlists))

    if st.button("Generate recommendations", type="primary"):
        sp = st.session_state.sp
        try:
            with st.spinner(f"Analyzing '{selected}'..."):
                results = recommend(df, features, get_playlist_tracks(sp, playlists[selected]), **settings)
                results["url"] = get_album_art(sp, results["track_id"].tolist())
        except SPOTIFY_ERRORS as e:
            st.error(f"Spotify request failed: {e}")
            return
        # Kept in the session so the results survive moving a slider.
        st.session_state.results = (selected, results)

    if "results" in st.session_state:
        name, results = st.session_state.results
        if results.empty:
            st.warning(f"No track of '{name}' is in the dataset. Try another playlist.")
            return
        st.subheader(f"Top {len(results)} recommendations for '{name}'")
        show_results(results)


if __name__ == "__main__":
    main()
