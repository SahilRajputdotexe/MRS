# MRS - Music Recommendation System

Recommends songs based on your Spotify playlists, from a dataset of about 90,000 tracks. Use it from the command line or in a web UI.

## How It Works

1. **Features** - each track is described by its genres (TF-IDF), nine audio features such as danceability and tempo (scaled to 0-1), and its popularity (one-hot, in buckets of 5 points).
2. **Playlist profile** - the features of your playlist's tracks are added up, with recently added tracks counting more.
3. **Ranking** - tracks are ranked by cosine similarity to the profile. Songs you already have, including re-releases of them, are left out.

Only playlist tracks that are in the dataset add to the profile.

## Setup

You need Python 3.10+ and an app in the [Spotify developer dashboard](https://developer.spotify.com/dashboard).

```bash
git clone https://github.com/SahilRajputdotexe/MRS.git
cd MRS
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Then:

1. Put your app's client ID and secret in `.env`.
2. In the dashboard, register both redirect URIs: `http://127.0.0.1:8881/` (command line) and `http://127.0.0.1:8501/` (web UI).

The [Spotify tracks dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) is included as `dataset.csv`. Set `MRS_DATASET_PATH` to use another copy.

## Usage

### Command line

```bash
python main.py                                   # choose from your playlists
python main.py "Playlist 1" "Playlist 2"
python main.py "My Playlist" --top-k 10 --no-viz
```

| Option | Default | Description |
|---|---|---|
| `-k`, `--top-k` | 25 | Number of recommendations |
| `-w`, `--weight-factor` | 1.06 | Recency bias; 1 disables it |
| `--pop-weight` | 0.15 | Popularity weight relative to genre |
| `--audio-weight` | 0.2 | Audio feature weight relative to genre |
| `--no-viz` | off | Skip the album art window |

### Web UI

```bash
streamlit run app.py
```

Open <http://127.0.0.1:8501>. Use this address rather than `localhost`, so that it matches the redirect URI.

### Docker

```bash
docker compose up --build
```

This serves the web UI at the same address.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
mypy *.py
pytest
```

| File | Purpose |
|---|---|
| `recommender.py` | Dataset loading, features and ranking |
| `spotify_client.py` | Spotify login, playlists and album art |
| `visualization.py` | Album art window for the command line |
| `main.py` | Command line interface |
| `app.py` | Streamlit web UI |
| `config.py` | Settings and defaults |
