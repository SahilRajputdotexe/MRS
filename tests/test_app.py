"""Runs the real Streamlit script with a fake Spotify client."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
import spotify_client

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch, dataset_path):
    monkeypatch.setattr(config, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(spotify_client, "SPOTIFY_CLIENT_ID", "id")
    monkeypatch.setattr(spotify_client, "SPOTIFY_CLIENT_SECRET", "secret")
    st.cache_resource.clear()
    return AppTest.from_file(APP, default_timeout=30)


@pytest.fixture
def logged_in_app(app, fake_spotify):
    app.session_state["sp"] = fake_spotify
    app.session_state["playlists"] = {"Mix": "p1", "Empty": "p3"}
    return app.run()


def test_asks_for_login(app):
    app.run()
    assert not app.exception
    assert "Connect your Spotify account" in app.info[0].value


def test_missing_credentials_are_reported(app, monkeypatch):
    monkeypatch.setattr(spotify_client, "SPOTIFY_CLIENT_ID", "")
    app.run()
    assert not app.exception
    assert "SPOTIFY_CLIENT_ID" in app.error[0].value


def test_rejects_login_it_did_not_start(app):
    app.query_params["state"] = "forged"
    app.query_params["code"] = "code"
    app.run()
    assert not app.exception
    assert "expired" in app.error[0].value
    assert "sp" not in app.session_state


def test_completes_login(app, monkeypatch, fake_spotify):
    app.run()
    state = app.session_state["login_state"]
    codes = []
    monkeypatch.setattr(
        "spotipy.oauth2.SpotifyOAuth.get_access_token", lambda self, code, **kwargs: codes.append(code)
    )
    monkeypatch.setattr("spotipy.Spotify", lambda auth_manager: fake_spotify)

    redirected = AppTest.from_file(APP, default_timeout=30)  # Spotify's redirect opens a new session
    redirected.query_params["state"] = state
    redirected.query_params["code"] = "abc"
    redirected.run()
    assert not redirected.exception
    assert codes == ["abc"]
    assert redirected.selectbox[0].options == ["Mix", "Mix (2)", "Empty"]


def test_results_survive_a_settings_change(logged_in_app):
    app = logged_in_app
    app.button[0].click().run()
    assert not app.exception
    assert app.text[0].value == "Pop Two"
    app.sidebar.slider[2].set_value(1.0).run()
    assert not app.exception
    assert app.text[0].value == "Pop Two"


def test_empty_playlist_is_reported(logged_in_app):
    logged_in_app.selectbox[0].select("Empty").run()
    logged_in_app.button[0].click().run()
    assert not logged_in_app.exception
    assert "Empty" in logged_in_app.warning[0].value
