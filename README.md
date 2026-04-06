# MRS - Music Recommendation System

A content-based music recommendation engine that analyzes your Spotify playlists and suggests new songs using TF-IDF vectorization, one-hot encoding, and cosine similarity.

## How It Works

1. **Feature Engineering** - Builds a feature matrix from 114k+ Spotify tracks using:
   - TF-IDF vectors of track genres
   - One-hot encoded popularity quintiles
   - Min-max scaled audio features (danceability, energy, tempo, etc.)

2. **Temporal Weighting** - Recently added playlist tracks are weighted higher, so recommendations reflect your current taste.

3. **Cosine Similarity** - Compares your playlist's weighted feature vector against all non-playlist tracks to find the closest matches.

## Setup

### Prerequisites

- Python 3.10+
- A [Spotify Developer](https://developer.spotify.com/dashboard) application (for API credentials)
- The [Spotify tracks dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) saved as `dataset.csv` in the project root

### Installation

```bash
# Clone the repository
git clone https://github.com/SahilRajputdotexe/MRS.git
cd MRS

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Configure credentials
cp .env.example .env
# Edit .env with your Spotify Client ID and Client Secret
```

## Usage

### CLI (Command Line)

```bash
# Interactive mode (prompts for playlist selection)
python main.py

# Specify playlist(s) directly
python main.py "My Playlist Name"
python main.py "Playlist 1" "Playlist 2"

# Customize recommendations
python main.py "My Playlist" --top-k 10 --weight-factor 1.1

# Skip visualization
python main.py "My Playlist" --no-viz

# Force rebuild feature cache
python main.py --rebuild-cache
```

### Web UI (Streamlit)

```bash
streamlit run app.py
```

Opens a browser at `http://localhost:8501` with:
- Interactive playlist selection
- Tunable weight sliders (popularity, audio features, recency)
- Album art grid with match percentages
- Full results table

### Docker

```bash
# Build and run
docker compose up --build

# Access at http://localhost:8501
```

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `playlists` | _(interactive)_ | Playlist name(s) to process |
| `-k, --top-k` | 25 | Number of recommendations |
| `-w, --weight-factor` | 1.06 | Temporal decay (higher = more recency bias) |
| `--pop-weight` | 0.15 | Popularity feature weight |
| `--audio-weight` | 0.2 | Audio feature weight |
| `--no-viz` | false | Skip album art visualization |
| `--rebuild-cache` | false | Force rebuild feature cache |

## Project Structure

```
MRS/
├── main.py              # Core recommendation engine + CLI
├── app.py               # Streamlit web UI
├── config.py            # Configuration and constants
├── tests/
│   └── test_recommendation.py  # Unit tests
├── .github/
│   └── workflows/
│       └── ci.yml       # GitHub Actions CI pipeline
├── Dockerfile           # Container image definition
├── docker-compose.yml   # Container orchestration
├── requirements.txt     # Python dependencies
├── .env.example         # Template for API credentials
├── .gitignore           # Git ignore rules
└── dataset.csv          # Spotify tracks dataset (not tracked in git)
```

## Testing

```bash
# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=. --cov-report=term-missing
```

## Configuration

All tunable parameters are in `config.py`:

| Constant | Default | Description |
|---|---|---|
| `POPULARITY_OHE_WEIGHT` | 0.15 | Weight for popularity features |
| `AUDIO_FEATURE_WEIGHT` | 0.2 | Weight for audio features |
| `TOP_K_RECOMMENDATIONS` | 25 | Number of recommendations to generate |
| `DEFAULT_WEIGHT_FACTOR` | 1.06 | Temporal decay factor |
| `SPOTIFY_PLAYLIST_PAGE_SIZE` | 100 | Tracks per API page (handles pagination) |

## Performance

- **Feature caching**: The feature matrix is cached as a `.parquet` file after first build. Subsequent runs load instantly.
- **Parallel image fetching**: Album covers are downloaded concurrently using a thread pool (10 workers).
- **Playlist pagination**: Playlists with 100+ tracks are fully supported via automatic Spotify API pagination.
