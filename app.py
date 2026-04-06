"""
MRS - Streamlit Web UI

Interactive web interface for the Music Recommendation System.
Run with: streamlit run app.py
"""

import logging
import streamlit as st
import pandas as pd

from config import (
    AUDIO_FEATURE_WEIGHT,
    DATASET_PATH,
    DEFAULT_WEIGHT_FACTOR,
    FEATURE_CACHE_PATH,
    POPULARITY_OHE_WEIGHT,
    TOP_K_RECOMMENDATIONS,
)
from main import (
    create_necessary_playlist,
    generate_playlist_feature,
    generate_playlist_recommendations,
    get_spotify_client,
    get_user_playlists,
    load_or_build_features,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="MRS - Music Recommendations", page_icon="🎵", layout="wide")


@st.cache_data(show_spinner="Loading dataset and building features...")
def cached_load_features():
    """Load and cache the dataset + feature set across Streamlit reruns."""
    return load_or_build_features(DATASET_PATH, FEATURE_CACHE_PATH)


def render_track_card(col, track_name: str, artist: str, url: str, similarity: float):
    """Render a single track recommendation as a card."""
    with col:
        if url:
            st.image(url, use_container_width=True)
        st.markdown(f"**{track_name}**")
        st.caption(f"{artist}")
        st.progress(min(similarity, 1.0), text=f"Match: {similarity:.1%}")


def main():
    st.title("MRS - Music Recommendation System")
    st.markdown("Get personalized song recommendations based on your Spotify playlists.")

    # ─── Sidebar: Settings ────────────────────────────────────────────────
    with st.sidebar:
        st.header("Settings")

        top_k = st.slider(
            "Number of recommendations",
            min_value=5, max_value=50,
            value=TOP_K_RECOMMENDATIONS, step=5,
        )
        weight_factor = st.slider(
            "Recency bias (weight factor)",
            min_value=1.0, max_value=1.3,
            value=DEFAULT_WEIGHT_FACTOR, step=0.01,
            help="Higher values weight recently added songs more heavily.",
        )
        st.divider()
        st.caption("Feature Weights")
        pop_weight = st.slider("Popularity weight", 0.0, 1.0, POPULARITY_OHE_WEIGHT, 0.05)
        audio_weight = st.slider("Audio feature weight", 0.0, 1.0, AUDIO_FEATURE_WEIGHT, 0.05)

        st.divider()
        if st.button("Clear cache and reload"):
            st.cache_data.clear()
            st.rerun()

    # ─── Load Data ────────────────────────────────────────────────────────
    try:
        spotify_df, feature_set = cached_load_features()
    except FileNotFoundError:
        st.error(
            "Dataset not found. Please download it from "
            "[Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) "
            "and save as `dataset.csv` in the project root."
        )
        return

    # ─── Spotify Auth ─────────────────────────────────────────────────────
    if "sp" not in st.session_state:
        st.info(
            "Connect your Spotify account to get started. "
            "Make sure your `.env` file has valid credentials."
        )
        if st.button("Connect to Spotify"):
            with st.spinner("Authenticating..."):
                try:
                    st.session_state.sp = get_spotify_client()
                    st.session_state.id_name, st.session_state.list_photo = get_user_playlists(
                        st.session_state.sp
                    )
                    st.rerun()
                except SystemExit:
                    st.error("Authentication failed. Check your .env credentials.")
                    return
        return

    sp = st.session_state.sp
    id_name = st.session_state.id_name

    # ─── Playlist Selection ───────────────────────────────────────────────
    st.subheader("Select a Playlist")
    playlist_names = list(id_name.keys())

    if not playlist_names:
        st.warning("No playlists found in your Spotify account.")
        return

    selected_playlist = st.selectbox("Choose a playlist:", playlist_names)

    # Show playlist cover if available
    playlist_id = id_name[selected_playlist]
    if playlist_id in st.session_state.get("list_photo", {}):
        st.image(st.session_state.list_photo[playlist_id], width=200)

    if st.button("Generate Recommendations", type="primary"):
        with st.spinner(f"Analyzing '{selected_playlist}'..."):
            playlist = create_necessary_playlist(sp, selected_playlist, id_name, spotify_df)

            if playlist.empty:
                st.warning(
                    f"No tracks from '{selected_playlist}' matched the dataset. "
                    "Try a playlist with more popular/mainstream tracks."
                )
                return

            st.success(f"Matched {len(playlist)} tracks from your playlist to the dataset.")

            playlist_vector, nonplaylist_vector = generate_playlist_feature(
                feature_set, playlist, weight_factor
            )

            recommendations = generate_playlist_recommendations(
                sp, spotify_df, playlist_vector, nonplaylist_vector, top_k=top_k
            )

        # ─── Display Results ──────────────────────────────────────────────
        st.subheader(f"Top {len(recommendations)} Recommendations")

        # Grid layout: 5 columns
        for row_start in range(0, len(recommendations), 5):
            cols = st.columns(5)
            for j, col in enumerate(cols):
                idx = row_start + j
                if idx >= len(recommendations):
                    break
                row = recommendations.iloc[idx]
                render_track_card(
                    col,
                    track_name=row["track_name"],
                    artist=row["artists"],
                    url=row.get("url", ""),
                    similarity=row["sim"],
                )

        # ─── Data Table ──────────────────────────────────────────────────
        with st.expander("View full results table"):
            display_cols = ["track_name", "artists", "track_genre", "popularity", "sim"]
            available = [c for c in display_cols if c in recommendations.columns]
            st.dataframe(
                recommendations[available].reset_index(drop=True),
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
