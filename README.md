# Movie Recommendation System

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange.svg)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-TMDB%205000-01d277.svg)](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

A complete content-based movie recommendation application built with **Python, pandas, scikit-learn, and Streamlit**. The system uses the TMDB 5000 Movie Dataset to find movies that share similar plots, genres, keywords, actors, and directors.

Users can search for a movie, choose how many recommendations to display, and receive:

- A ranked list of similar movies
- A cosine-similarity percentage for every result
- Movie posters when a TMDB API key is configured
- A short movie overview
- A real explanation of shared genres, cast, directors, and keywords

All preprocessing, vectorization, model loading, and recommendations are performed locally. An internet connection is only required for optional TMDB poster requests.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [How the Recommendation System Works](#how-the-recommendation-system-works)
- [Dataset](#dataset)
- [Technology Stack](#technology-stack)
- [Project Architecture](#project-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Using the Streamlit Application](#using-the-streamlit-application)
- [Optional TMDB Poster Integration](#optional-tmdb-poster-integration)
- [Command-Line Usage](#command-line-usage)
- [Preprocessing and Model Details](#preprocessing-and-model-details)
- [Model Evaluation](#model-evaluation)
- [Example Recommendations](#example-recommendations)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

---

## Project Overview

The goal of this project is to demonstrate an explainable content-based recommender system from beginning to end. It combines movie metadata into a text document for every movie, converts those documents into numerical feature vectors, and identifies the nearest neighbors of a selected movie.

The project is suitable for:

- Python and machine learning learning projects
- Demonstrating content-based filtering
- Understanding natural-language feature engineering
- Learning about sparse matrices and cosine similarity
- Practicing a complete Streamlit application deployment
- Portfolio, coursework, and academic presentations

This is not a rating-based collaborative recommender. It does not learn from other users or maintain viewing history. If two users select the same movie, they receive the same recommendations.

---

## Key Features

- Search or select a movie from an interactive Streamlit interface
- Match titles exactly or use fuzzy matching for typos
- Generate between 3 and 20 recommendations
- Remove the selected movie from its own recommendation list
- Calculate cosine-similarity scores
- Display shared genre, director, cast, and keyword explanations
- Fetch optional movie posters from TMDB
- Use automatic fallback placeholders when no poster or API key is available
- Cache the processed data and fitted model for faster Streamlit interactions
- Save trained artifacts locally for reuse across app starts
- Automatically rebuild stale or missing model artifacts
- Include an illustrative Precision@K demonstration
- Display clear setup instructions when the source dataset is missing

---

## How the Recommendation System Works

The complete recommendation pipeline is:

```text
Two TMDB CSV files
        |
        v
Merge on TMDB movie ID
        |
        v
Clean missing and duplicate records
        |
        v
Parse genres, keywords, cast, and crew
        |
        v
Normalize and combine selected metadata into "tags"
        |
        v
CountVectorizer: text documents -> sparse numerical vectors
        |
        v
NearestNeighbors: cosine-distance similarity index
        |
        v
Rank similar movies and exclude the selected movie
        |
        v
Return titles, scores, metadata, and explanations
```

### 1. Feature Engineering

For every movie, `preprocess.py` creates a combined `tags` document using:

| Feature | Processing |
|---|---|
| Overview | Lowercased and split into words |
| Genres | Parsed from TMDB JSON and converted into normalized tokens |
| Keywords | Parsed from TMDB JSON and converted into normalized tokens |
| Cast | The three highest-billed cast members are selected |
| Director | Extracted from the crew list where `job == "Director"` |

Multi-word metadata is converted into one token. For example:

```text
Science Fiction -> sciencefiction
Sam Worthington -> samworthington
Christopher Nolan -> christophernolan
```

This prevents a person or genre name from being split into separate generic words that may incorrectly match unrelated content.

### 2. Text Vectorization

`recommender.py` uses `CountVectorizer` to transform the combined text documents into a sparse numeric matrix:

- `max_features=5000` limits the vocabulary to the 5000 most frequent features
- `stop_words="english"` removes common words such as "the", "and", and "is"
- Each row represents one movie
- Each column represents one retained word or normalized metadata token
- Each cell represents the frequency of that token in the movie's combined tags

The fitted model creates a feature matrix with shape `(4800, 5000)` and 133,531 stored non-zero values. Sparse storage avoids storing thousands of zero values for every movie.

### 3. Cosine Similarity

Cosine similarity compares the angle between two movie feature vectors:

\[
\text{cosine similarity}(A,B)=\frac{A\cdot B}{||A||\times||B||}
\]

The value ranges from 0 to 1:

- `1.0`: the vectors point in the same direction and are maximally similar
- `0.0`: there is no shared non-zero feature
- Intermediate values: partial similarity

The application converts cosine distance into similarity using:

```text
similarity = 1 - cosine distance
```

Cosine similarity is preferable to a raw dot product here because it is less affected by differences in document length.

### 4. Nearest-Neighbor Search

The project fits a `NearestNeighbors` index with:

- `metric="cosine"`
- `algorithm="brute"`

It requests one extra neighbor because the selected movie is always the closest result. The selected movie is then excluded from the response.

The process is memory-efficient for this dataset: the application stores a sparse feature matrix rather than a full 4800 by 4800 pairwise similarity matrix.

### 5. Recommendation Explanation

Every recommendation contains a set of deterministic explanations generated from the processed metadata. The explanation compares the selected movie and recommended movie and reports intersections in:

1. Genres
2. Directors
3. Cast
4. Keywords

Explanations are based on actual shared metadata; they are not random or generated by an external AI API.

---

## Dataset

This project uses the **TMDB 5000 Movie Dataset**, containing two linked CSV files:

| File | Purpose |
|---|---|
| `data/tmdb_5000_movies.csv` | Movies, plots, genres, keywords, release information, popularity, and votes |
| `data/tmdb_5000_credits.csv` | Cast and crew information for each movie |

The tables are joined using `movies.id == credits.movie_id`.

The original public dataset is available through [TMDB Movie Metadata on Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata). Both CSV files are already expected to exist in the local `data/` directory.

### Dataset Cleaning

The preprocessing module:

- Fills missing overviews and taglines with empty strings
- Drops records with no title or TMDB ID
- Removes duplicate IDs and duplicate titles
- Parses JSON-like strings safely with `ast.literal_eval`
- Keeps the first director found in the crew list
- Keeps up to three cast members
- Creates separate normalized and display-friendly metadata fields
- Drops movies that have no usable text after feature engineering
- Saves the processed DataFrame as `models/processed_movies.pkl`

The final processed dataset contains approximately 4,800 unique movies.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.9+ | Primary implementation language |
| pandas | CSV loading, merging, cleaning, and DataFrame operations |
| NumPy | Numerical support used by the data science stack |
| scikit-learn | Count vectorization and nearest-neighbor similarity search |
| Streamlit | Interactive browser-based user interface |
| python-dotenv | Loading the optional TMDB API key from `.env` |
| Requests | Optional poster API calls |
| TMDB API | Optional movie poster retrieval |

---

## Project Architecture

```text
data/tmdb_5000_movies.csv
data/tmdb_5000_credits.csv
              |
              v
preprocess.py
  - merge datasets
  - clean records
  - parse metadata
  - build normalized tags
              |
              v
models/processed_movies.pkl
              |
              v
recommender.py
  - fit CountVectorizer
  - fit NearestNeighbors
  - fuzzy title lookup
  - recommendation ranking
  - shared-feature explanation
              |
              v
models/vectorizer.pkl
models/feature_matrix.pkl
models/nn_model.pkl
              |
              v
app.py
  - Streamlit interface
  - movie selection
  - result cards
  - poster lookup
  - evaluation view
```

The modules have separate responsibilities:

- `preprocess.py`: data cleaning and feature engineering only
- `recommender.py`: vectorization, similarity search, lookup, and explanations
- `app.py`: interface and application orchestration

---

## Project Structure

```text
Movie_Recommendation_System/
├── app.py                     # Streamlit application
├── recommender.py             # Vectorization and recommendation logic
├── preprocess.py              # Data cleaning and feature engineering
├── requirements.txt           # Python dependencies
├── .env.example               # Example optional API configuration
├── .gitignore                 # Ignored environments, secrets, and model files
├── README.md                  # Project documentation
├── data/
│   ├── tmdb_5000_movies.csv   # Movie metadata
│   └── tmdb_5000_credits.csv  # Cast and crew metadata
└── models/
    ├── processed_movies.pkl   # Cleaned DataFrame
    ├── vectorizer.pkl         # Fitted CountVectorizer
    ├── feature_matrix.pkl     # Sparse movie feature matrix
    └── nn_model.pkl           # Fitted cosine NearestNeighbors index
```

The files inside `models/` can be regenerated and are ignored by Git. This allows the app to rebuild them when the dataset or processed model changes.

---

## Installation

### Requirements

- Python 3.9 or newer
- `pip`
- A virtual environment is recommended
- Git, if cloning the repository

### Windows

```powershell
git clone https://github.com/msdcitskills-stack/Movie_Recommendation_System.git
cd Movie_Recommendation_System

python -m venv venv
.\venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS or Linux

```bash
git clone https://github.com/msdcitskills-stack/Movie_Recommendation_System.git
cd Movie_Recommendation_System

python3 -m venv venv
source venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Confirm that these files exist before starting:

```text
data/tmdb_5000_movies.csv
data/tmdb_5000_credits.csv
```

---

## Running the Application

### Recommended: run the complete app

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit, normally:

```text
http://localhost:8501
```

The app automatically performs the following tasks on the first run:

1. Loads or creates `models/processed_movies.pkl`
2. Loads cached model files or builds new ones
3. Fits `CountVectorizer`
4. Builds the cosine `NearestNeighbors` index
5. Renders the recommendation and evaluation tabs

### Run individual pipeline stages

```bash
# Clean and merge the source datasets
python preprocess.py

# Build the vectorizer and nearest-neighbor model
python recommender.py

# Launch the web interface
streamlit run app.py
```

`python recommender.py` performs a quick smoke test by requesting recommendations for Avatar.

---

## Using the Streamlit Application

### Recommend Tab

The **Recommend** tab provides two movie-selection methods:

#### Pick from list

1. Enter text in **Search movies** to filter titles
2. Select a movie from the dropdown
3. Set the number of recommendations using the slider
4. Click **Recommend**

The dropdown is limited to 300 matching titles at a time to keep the interface responsive.

#### Type a title

1. Enter a movie title manually
2. Set the number of recommendations
3. Click **Recommend**

The lookup:

- Ignores capitalization
- Tries exact title matching first
- Uses fuzzy matching for moderately close titles
- Returns suggestions for misspelled or unknown titles

### Recommendation Cards

Every result card includes:

- Optional TMDB poster or a built-in placeholder
- Movie title
- Genre list
- Similarity percentage
- Short overview
- An expandable **Why was this recommended?** explanation

If no specific shared metadata is found, the card explains that the recommendation was based on the overall text profile.

### About & Evaluation Tab

The second tab explains the content-based pipeline, recommender evaluation concepts, project limitations, and an interactive illustrative Precision@K example.

---

## Optional TMDB Poster Integration

Poster images are optional. The recommendation engine does not require an API key.

### Enable posters

1. Create a TMDB account and generate an API key:

   [TMDB API Settings](https://www.themoviedb.org/settings/api)

2. Copy `.env.example` to `.env`:

   Windows:

   ```powershell
   Copy-Item .env.example .env
   ```

   macOS/Linux:

   ```bash
   cp .env.example .env
   ```

3. Replace the example value in `.env`:

   ```dotenv
   TMDB_API_KEY=your_real_tmdb_api_key
   ```

4. Restart Streamlit.

Poster responses are cached for 24 hours. Missing keys, network failures, rate limits, and missing poster images safely fall back to placeholders.

Never commit `.env` or publish your real API key.

---

## Command-Line Usage

Use the recommendation function directly in Python:

```python
from recommender import recommend

output = recommend("Avatar", 5)

if output["status"] == "ok":
    print(output["results"][["title", "similarity", "genres_display"]])
else:
    print(output["suggestions"])
```

The function returns:

```text
status        "ok" or "not_found"
matched_title The title resolved by exact or fuzzy matching
results       DataFrame of ranked recommendations
suggestions   Suggested titles when the movie is not found
```

An explicit recommendation call can also reuse already loaded artifacts:

```python
from recommender import (
    get_or_build_model,
    load_processed_movies,
    recommend,
)

df = load_processed_movies()
vectorizer, feature_matrix, nn_model = get_or_build_model(df)

output = recommend(
    "The Dark Knight",
    10,
    df,
    vectorizer,
    feature_matrix,
    nn_model,
)
```

---

## Preprocessing and Model Details

### JSON Parsing

TMDB stores fields such as genres and cast as JSON-like strings inside the CSV files. The project safely parses these strings using `ast.literal_eval`.

It does not use Python `eval`, preventing arbitrary code execution from untrusted CSV text.

### Data Deduplication

Rows are deduplicated:

1. By TMDB `id`
2. By title

The first occurrence is retained.

### Model Artifacts

| Artifact | Description |
|---|---|
| `processed_movies.pkl` | Cleaned and feature-engineered DataFrame |
| `vectorizer.pkl` | Fitted 5000-feature `CountVectorizer` |
| `feature_matrix.pkl` | Sparse `(4800, 5000)` movie feature matrix |
| `nn_model.pkl` | Fitted brute-force cosine-neighbor index |

If the model artifacts are missing or unreadable, or if the matrix row count differs from the processed dataset, the app rebuilds the model.

Streamlit caches the model in memory with `st.cache_resource`, so it is not rebuilt on every widget interaction. The poster API is cached separately with `st.cache_data`.

---

## Model Evaluation

Recommender systems do not have a single standard "accuracy" value in the same way a classifier does. There may be no objective answer to which movie should be recommended.

This project uses several transparent evaluation approaches:

### Similarity Inspection

Each card displays an actual cosine-similarity percentage. Higher scores indicate more similar text feature vectors.

### Qualitative Example Testing

Known relationships can be tested manually, such as:

- Sequels and franchise entries
- Movies with the same director
- Movies with the same principal cast
- Movies within closely related genres

### Illustrative Precision@K

Precision@K is:

\[
\text{Precision@K}=\frac{\text{number of relevant results in top K}}{K}
\]

Real Precision@K requires user feedback, ratings, watch history, or relevance judgments. This project does not have that information.

Instead, the app provides a clearly labeled teaching heuristic:

```text
A recommendation is considered relevant for this demo
only if it shares at least one genre with the query movie.
```

This is **not** presented as validated model accuracy and should not be used as a production quality metric.

---

## Example Recommendations

### Avatar

Avatar has strong science-fiction, fantasy, action, and adventure signals. It can reasonably recommend movies with similar environmental, alien, space, and adventure concepts.

### The Dark Knight Rises

Results may include Batman films and movies sharing:

- Christopher Nolan
- Christian Bale
- Batman or Gotham-related keywords
- Crime, thriller, or action genres

### Search Behavior

Example search and fuzzy-matching behavior:

```text
Avatar                  -> exact match
avatar                  -> case-insensitive exact match
The Dark Night          -> may fuzzy-match The Dark Knight
Dark Kinght             -> may provide the close title suggestions
zzzxxyy                 -> no match or a few low-confidence suggestions
```

The actual ranking depends on the processed dataset and the movie metadata.

---

## Limitations

### Content-Only Recommendations

The system never learns from the preferences of other users. It cannot identify relationships that exist because of community behavior rather than shared metadata.

### Cold-Start and Sparse Metadata

Movies with missing plots, genres, keywords, cast, or directors can have weak text profiles and poor recommendations.

### Static Vocabulary

The vocabulary is fixed when `CountVectorizer` is fitted. Words absent from the original dataset cannot be matched after model training.

### Overspecialization

The system tends to recommend sequels or movies from the same genre, cast, or director. It may provide less serendipity than a collaborative or hybrid system.

### No Quality or Freshness Ranking

Similarity is independent of:

- Rating
- Revenue
- Critical quality
- Viewer popularity
- Release freshness
- Personal viewing history

A poorly rated but content-similar movie can rank above a less-similar but highly rated movie.

### No Persistent Personalization

There are no accounts, profiles, ratings, or user feedback storage. Every user receives the same result for the same selected movie.

---

## Troubleshooting

### Dataset Not Found

Error:

```text
TMDB dataset was not found
```

Place both source CSV files at:

```text
data/tmdb_5000_movies.csv
data/tmdb_5000_credits.csv
```

Then restart Streamlit.

### Posters Are Missing

The app works without posters. If posters do not appear:

- Confirm `.env` exists
- Confirm `TMDB_API_KEY` contains a valid key
- Restart Streamlit
- Check internet access
- Confirm the TMDB API is reachable
- Remember that poster lookups are cached for 24 hours

### Port Is Already in Use

Run Streamlit on another port:

```bash
streamlit run app.py --server.port 8502
```

### Wrong Python Environment

From the active virtual environment, run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Using `python -m streamlit` ensures the app and packages use the same interpreter.

### Model Is Outdated

Delete or regenerate the ignored model files:

```bash
python preprocess.py
python recommender.py
```

If the model matrix size does not match the processed DataFrame, `get_or_build_model()` rebuilds it automatically.

---

## Future Improvements

- Replace raw counts with TF-IDF to reduce the effect of common metadata words
- Add weights for genres, keywords, cast, director, and overview terms
- Use stemming or lemmatization for overview words
- Add collaborative filtering using a user-rating matrix
- Create a hybrid recommender that combines content and collaborative scores
- Add user accounts and viewing-history personalization
- Add persistent ratings and liked-movie collections
- Display release year, runtime, and vote information
- Improve poster loading with remote-image fallback handling
- Cache recommendations for popular queries
- Use approximate nearest-neighbor search for a larger dataset
- Add automated unit and integration tests
- Add Docker support and cloud deployment
- Expose the recommendation function through a REST API

---

## Contributing

Contributions can include:

- Adding tests
- Improving preprocessing
- Improving title matching
- Enhancing the Streamlit interface
- Adding evaluation metrics
- Improving documentation
- Refactoring model-loading logic
- Adding new deployment options

Before contributing:

1. Create a new branch
2. Keep changes focused
3. Test preprocessing and recommendation behavior
4. Do not commit `.env` or API secrets
5. Update this README for user-visible changes

---

## License

No license file is currently included in this repository. The source code and documentation should not be redistributed or reused commercially until a license is added by the repository owner.
