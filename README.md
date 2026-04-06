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

- Python 3.9+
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

```bash
# Interactive mode (prompts for playlist selection)
python main.py

# Specify playlist(s) directly
python main.py "My Playlist Name"
python main.py "Playlist 1" "Playlist 2"
```

The system will:
- Authenticate with your Spotify account
- List your playlists
- Generate top 25 recommendations for each selected playlist
- Display album art in a grid visualization

## Project Structure

```
MRS/
├── main.py            # Core recommendation engine
├── config.py          # Configuration and constants
├── requirements.txt   # Python dependencies
├── .env.example       # Template for API credentials
├── .gitignore         # Git ignore rules
└── dataset.csv        # Spotify tracks dataset (not tracked in git)
```

## Configuration

All tunable parameters are in `config.py`:

| Constant | Default | Description |
|---|---|---|
| `POPULARITY_OHE_WEIGHT` | 0.15 | Weight for popularity features |
| `AUDIO_FEATURE_WEIGHT` | 0.2 | Weight for audio features (danceability, etc.) |
| `TOP_K_RECOMMENDATIONS` | 25 | Number of recommendations to generate |
| `DEFAULT_WEIGHT_FACTOR` | 1.06 | Temporal decay factor (higher = more recency bias) |
