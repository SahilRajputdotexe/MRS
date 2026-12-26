import pytest

import main


@pytest.fixture
def cli(monkeypatch, fake_spotify, dataset_path):
    monkeypatch.setattr(main, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(main, "create_auth_manager", lambda: None)
    monkeypatch.setattr(main.spotipy, "Spotify", lambda auth_manager: fake_spotify)

    def run(*argv):
        monkeypatch.setattr("sys.argv", ["main.py", *argv])
        return main.main()

    return run


def test_prints_recommendations(cli, capsys):
    assert cli("Mix", "--no-viz", "-k", "1") == 0
    assert "Pop Two by Bob" in capsys.readouterr().out


def test_unknown_playlist_fails(cli):
    assert cli("Nope", "--no-viz") == 1


def test_empty_playlist_is_not_an_error(cli):
    assert cli("Empty", "--no-viz") == 0


def test_missing_dataset_fails(cli, monkeypatch):
    monkeypatch.setattr(main, "DATASET_PATH", "missing.csv")
    assert cli("Mix", "--no-viz") == 1


@pytest.mark.parametrize("argv", [["-k", "0"], ["-w", "0.5"], ["--pop-weight", "-1"], ["--audio-weight", "nan"]])
def test_rejects_invalid_settings(argv):
    with pytest.raises(SystemExit):
        main.parse_args(argv)
