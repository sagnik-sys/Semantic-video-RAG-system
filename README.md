# Semantic Video RAG System

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline that processes video content — including non-English speech — transcribes it, chunks it with timestamps, generates semantic embeddings, and answers natural language queries by pointing users to the exact video and timestamp where the answer is found.

---

## How It Works

The pipeline runs in 5 sequential stages, each handled by a dedicated script:

```
Videos → MP3 (process_video.py)
       → Transcribed JSON Chunks (creating_chunks.py)
       → Embeddings DataFrame (preprocess_json.py)
       → Semantic Query + LLM Answer (RAG.py)
```

---

## File Structure

```
Semantic-video-RAG-system/
├── process_video.py       # Stage 1: Convert videos to MP3 using ffmpeg
├── creating_chunks.py     # Stage 2: Transcribe audio → timestamped JSON chunks
├── preprocess_json.py     # Stage 3: Generate embeddings and save as .joblib
├── RAG.py                 # Stage 4: Query pipeline — retrieve + LLM response
├── read_chunks_demo.py    # Demo: Test embedding API connectivity
├── speech_to_text.py      # Standalone: Single-file transcription test
├── Input and Output/      # Sample input/output artifacts
└── .gitattributes
```

---

## Stage-by-Stage Breakdown

### Stage 1 — `process_video.py`
Converts every video file in the `Videos/` folder to numbered MP3 files in the `Audios/` folder using `ffmpeg`.

```python
# Converts the videos to mp3
import os, subprocess

mp3_fname = 1
files = os.listdir("Videos")
for file in files:
    subprocess.run(["ffmpeg", "-i", f"Videos/{file}", f"Audios/{mp3_fname}.mp3"])
    mp3_fname += 1
```

**Requires:** `ffmpeg` installed and accessible from PATH.

---

### Stage 2 — `creating_chunks.py`
Transcribes each MP3 using OpenAI Whisper (`large-v2` model). Supports non-English audio (set to Hindi → English translation). Each audio is split into timestamped segments and saved as a JSON file under `jsons/`.

```python
import whisper, json, os

model = whisper.load_model("large-v2")
audios = os.listdir("audios")

for audio in audios:
    title = audio.split("_")[1][:-4]
    result = model.transcribe(
        audio=f"Audeos/{audio}",
        language="hi",
        task="translate",
        word_timestamps=False
    )
    chunks = []
    for segment in result["segments"]:
        chunks.append({
            "title": title,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })
    chunks_with_metadata = {"chunks": chunks, "text": result["text"]}
    with open(f"jsons/{audio}.json", "w") as f:
        json.dump(chunks_with_metadata, f)
```

**Output format per JSON file:**
```json
{
  "chunks": [
    { "title": "VideoTitle", "start": 0.0, "end": 5.4, "text": "Translated text here" }
  ],
  "text": "Full transcript..."
}
```

> **Note:** There is a known typo in the source — the folder is referenced as both `audios` and `Audeos`. Ensure folder naming is consistent on your system.

---

### Stage 3 — `preprocess_json.py`
Reads all JSON files from `jsons/`, generates vector embeddings for each chunk using the `bge-m3` model via Ollama, and persists the resulting DataFrame as `embedding.joblib`.

```python

for json_file in jsons:
    embeddings = create_embedding([c['text'] for c in content['chunks']])
    for i, chunk in enumerate(content['chunks']):
        chunk['embedding'] = embeddings[i]
        my_dicts.append(chunk)
    

df = pd.DataFrame.from_records(my_dicts)
joblib.dump(df, "embedding.joblib")
```

**Embedding model:** `bge-m3` served locally via Ollama at `http://localhost:11434/api/embed`



---

### Stage 4 — `RAG.py`
The core RAG query engine. Takes a natural language prompt, embeds it, computes cosine similarity against all stored chunk embeddings, retrieves the top 10 most relevant chunks, and passes them as context to `deepseek-r1` via Ollama for a human-readable response.

```python
prompt = input("Enter Prompt: ")
prompt_embedding = create_embedding([prompt])[0]

similarity = cosine_similarity(np.vstack(df['embedding']), [prompt_embedding]).flatten()
top = 10
max_indx = similarity.argsort()[::-1][:top]
new_df = df.loc[max_indx]

# Context-aware prompt instructs the LLM to cite video title and timestamp
prompt = f'''Here are video subtitle chunks containing video title, video number,
start time in seconds, end time in seconds, the text at that time:
{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}
...
"{original_prompt}"
...guide the user to go to that particular video.'''

response = AI_model_response(prompt)["response"]
```

Saves both the constructed prompt to `prompt.txt` and the LLM response to `response.txt`.

**LLM model:** `deepseek-r1` served locally via Ollama at `http://localhost:11434/api/generate`

---

---

## Cosine Similarity — How Retrieval Works

Cosine similarity is the core retrieval mechanism in `RAG.py`. Rather than doing a keyword search, it measures the **semantic angle** between two vectors — the stored chunk embedding and the query embedding — regardless of their magnitude.

### The Math

Given two vectors **A** (chunk embedding) and **B** (query embedding):

```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

The result is always between **-1** and **1**:

| Score | Meaning |
|-------|---------|
| `1.0` | Vectors point in the exact same direction — semantically identical |
| `~0.7–0.9` | Highly similar meaning |
| `~0.4–0.6` | Loosely related |
| `0.0` | Completely unrelated |
| `< 0` | Opposite meaning (rare for text) |

### How It's Used in This Project

```python
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Stack all stored chunk embeddings into a 2D matrix
# Shape: (num_chunks, embedding_dim)
all_embeddings = np.vstack(df['embedding'])

# Embed the user's query → shape: (1, embedding_dim)
prompt_embedding = create_embedding([prompt])[0]

# Compute similarity of query against every chunk
similarity = cosine_similarity(all_embeddings, [prompt_embedding]).flatten()

# Rank chunks by score, take top 10
top = 10
max_indx = similarity.argsort()[::-1][:top]
best_chunks = df.loc[max_indx]
```

### Why Not Just Use Keywords?

The `bge-m3` embedding model encodes **meaning**, not words. This means:

- A query like *"how do I loop through a list?"* will match a chunk that says *"iterating over arrays"* — even though no word overlaps.
- It also works across languages since Whisper translated Hindi audio to English before embedding.

### Why Top 10?

Retrieving 10 chunks gives the LLM enough context to reason across multiple parts of the video course without exceeding token limits. The chunks are passed as structured JSON (title, video number, start/end timestamps, text) in the final prompt to `deepseek-r1`.

---

### Utility Scripts

**`read_chunks_demo.py`** — A minimal demo to verify that the Ollama embedding endpoint is reachable and returning valid vectors.

```python
def create_embedding(text):
    r = requests.post("http://localhost:11434/api/embeddings", json={
        "model": "bge-m3",
        "prompt": text
    })
    return r.json()

a = create_embedding("Cat sat on the mat")
print(a)
```

**`speech_to_text.py`** — Standalone single-file transcription test using Whisper `medium` model (Hindi → English).

```python
model = whisper.load_model("medium")
result = model.transcribe(audio="Audeos/1.mp3", language="hi", task="translate")
print(result["text"])
```

---

## Setup

### 1. System Dependencies

#### Python 3.8+
Verify your Python version:
```bash
python --version
```

#### ffmpeg
Required by `process_video.py` for video-to-audio conversion.

**macOS:**
```bash
brew install ffmpeg
```

**Ubuntu/Debian:**
```bash
sudo apt update && sudo apt install ffmpeg
```

**Windows:**  
Download from [https://ffmpeg.org/download.html](https://ffmpeg.org/download.html) and add to your system PATH.

Verify install:
```bash
ffmpeg -version
```

#### Ollama
Required to serve both the embedding model (`bge-m3`) and the LLM (`deepseek-r1`) locally.

**macOS / Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:** Download the installer from [https://ollama.com/download](https://ollama.com/download).

Start the Ollama server:
```bash
ollama serve
```

The server runs at `http://localhost:11434` by default. Keep this running in the background whenever using the pipeline.

---

### 2. Clone the Repository

```bash
git clone https://github.com/sagnik-sys/Semantic-video-RAG-system.git
cd Semantic-video-RAG-system
```

---

### 3. Install Python Packages

```bash
pip install openai-whisper requests numpy pandas scikit-learn joblib
```

> **Note:** `openai-whisper` also requires `torch`. If not already installed, follow the [PyTorch install guide](https://pytorch.org/get-started/locally/) for your platform. GPU support significantly speeds up Whisper transcription.

---

### 4. Pull Ollama Models

```bash
ollama pull bge-m3
ollama pull deepseek-r1
```

`bge-m3` is the embedding model (~1.2 GB). `deepseek-r1` is the LLM used for generating answers (size varies by variant — defaults to `deepseek-r1:7b` if no tag is specified).

Verify both models are available:
```bash
ollama list
```

---

### 5. Prepare Directory Structure

Create the required folders before running any scripts:

```bash
mkdir Videos Audios jsons
```

Place your video files (any format supported by ffmpeg, e.g. `.mp4`, `.mkv`, `.avi`) in the `Videos/` folder. File names should follow the pattern `<number>_<title>.<ext>` so the title extraction in `creating_chunks.py` works correctly (e.g. `1_IntroductionToPython.mp4`).

---

### 6. Verify Embedding API (Optional)

Before running the full pipeline, confirm Ollama's embedding endpoint is working:

```bash
python read_chunks_demo.py
```

You should see a JSON object with an `embedding` key containing a list of floats. If you get a connection error, make sure `ollama serve` is running.

---

## Input & Output

### Input

| Stage | Script | Expected Input |
|-------|--------|---------------|
| 1 | `process_video.py` | Video files in `Videos/` (any ffmpeg-supported format: `.mp4`, `.mkv`, `.avi`, etc.) |
| 2 | `creating_chunks.py` | MP3 files in `Audios/` named `1.mp3`, `2.mp3`, ... |
| 3 | `preprocess_json.py` | JSON transcript files in `jsons/` |
| 4 | `RAG.py` | `embedding.joblib` + user text prompt via stdin |

**Video file naming convention** (for Stage 2 title extraction):
```
<number>_<Title>.<ext>
e.g.  1_IntroductionToPython.mp4
      2_LoopsAndIterations.mp4
```
The `creating_chunks.py` script extracts the title via `audio.split("_")[1][:-4]`, so the part after the first underscore and before the extension becomes the chunk title stored in the JSON.

---

### Output

**Stage 1 → `Audios/`**
```
Audios/
├── 1.mp3
├── 2.mp3
└── 3.mp3
```

**Stage 2 → `jsons/`**

One JSON file per audio. Structure:
```json
{
  "chunks": [
    {
      "title": "IntroductionToPython",
      "start": 0.0,
      "end": 5.42,
      "text": " In this video we will look at the basics of Python."
    },
    {
      "title": "IntroductionToPython",
      "start": 5.42,
      "end": 11.8,
      "text": " Variables are containers for storing data values."
    }
  ],
  "text": "Full concatenated transcript of the entire video..."
}
```

**Stage 3 → `embedding.joblib`**

A serialized Pandas DataFrame with these columns:

| Column | Type | Description |
|--------|------|-------------|
| `title` | str | Video title extracted from filename |
| `start` | float | Chunk start time in seconds |
| `end` | float | Chunk end time in seconds |
| `text` | str | Translated transcript text for this segment |
| `chunk_id` | int | Global unique ID across all chunks |
| `embedding` | list[float] | `bge-m3` vector (1024-dimensional) |

**Stage 4 → stdout + files**

- **Console:** Top 10 matched chunk indices and their metadata (title, number, text), followed by the full LLM response
- **`prompt.txt`:** The full context-injected prompt sent to `deepseek-r1`
- **`response.txt`:** The raw LLM answer

Example response format:
```
The topic of list iteration is covered in Video 2 (LoopsAndIterations)
at around 45 seconds into the video (45s–72s). You can navigate directly
to that section to see the explanation with examples.
```

---

## Usage

Run the scripts in order:

```bash
# Stage 1: Extract audio from all videos
python process_video.py

# Stage 2: Transcribe and chunk all audio files
python creating_chunks.py

# Stage 3: Generate and store embeddings
python preprocess_json.py

# Stage 4: Ask a question about the video content
python RAG.py
```

When prompted in Stage 4:
```
Enter Prompt: What is taught about loops in the videos?
```

The system will return a response like:
> "The concept of loops is covered in Video 3 (Introduction to Python) starting at around 142 seconds. You can find the relevant section between timestamps 142s–178s..."


## Architecture Summary

```
┌─────────────┐     ffmpeg      ┌────────────┐
│  Videos/    │ ─────────────▶  │  Audios/   │
└─────────────┘                 └─────┬──────┘
                                      │ Whisper (large-v2)
                                      ▼
                               ┌────────────┐
                               │  jsons/    │  ← timestamped chunks
                               └─────┬──────┘
                                     │ bge-m3 (Ollama)
                                     ▼
                            ┌─────────────────┐
                            │ embedding.joblib │  ← vectors + metadata
                            └────────┬────────┘
                                     │ cosine similarity
                        User Prompt ─┤
                                     ▼
                            ┌─────────────────┐
                            │  deepseek-r1    │  ← LLM (Ollama)
                            │  (Ollama)       │
                            └────────┬────────┘
                                     │
                              response.txt + stdout
```

---

## Repository

**Author:** [sagnik-sys](https://github.com/sagnik-sys)  
**Repo:** [https://github.com/sagnik-sys/Semantic-video-RAG-system](https://github.com/sagnik-sys/Semantic-video-RAG-system) 

**Contact Information:** [sagnikbhattacharyya3@outlook.com](sagnikbhattacharyya3@outlook.com) 
