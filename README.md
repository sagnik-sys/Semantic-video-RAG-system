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
├── RAG.py                 # Stage 4: Query pipeline — retrieve + LLM response (TOP K)
├── RAG_dynamic_K.py       # Stage 4: Query pipeline — retrieve + LLM response (Dynamic K)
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

### Stage 4 — `RAG.py` & `RAG_dynamic_K.py`

The final stage answers user queries using **Retrieval-Augmented Generation (RAG)**. The user's query is embedded using **bge-m3**, and cosine similarity is computed against all stored transcript chunk embeddings. The retrieved chunks are then passed to **deepseek-r1** via Ollama to generate a timestamp-aware response.

The project provides two retrieval strategies:

- **`RAG.py` (Fixed Top-K Retrieval):** Always retrieves the top **K** most similar chunks (default: 10), providing a fixed amount of context for every query.

- **`RAG_dynamic_K.py` (Dynamic-K Retrieval):** Retrieves at least a minimum number of chunks and then includes additional chunks only if their similarity is within a configurable percentage of the best match. This adapts the context size to the query while avoiding irrelevant chunks.

```python
# Top-K Retrieval
similarity = similarity.flatten()

top = 10
max_indx = similarity.argsort()[::-1][:top]

```

```python
# Dynamic-K Retrieval
similarity = cosine_similarity(
    np.vstack(df["embedding"]),
    [prompt_embedding]
).flatten()

max_indx = dynamic_k(
    similarity,
    min_k=3,
    max_k=10,
    relative_threshold=0.85
)
```

Both implementations save the generated prompt to **`prompt.txt`** and the LLM response to **`response.txt`**.

**LLM model:** `deepseek-r1` served locally via Ollama at `http://localhost:11434/api/generate`

---

## Cosine Similarity and Retrieval

Both retrieval methods use **cosine similarity** to measure how semantically similar the user's query is to each transcript chunk.

```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

The similarity scores are then used differently:

- **Top-K Retrieval:** Sorts the chunks by similarity and always selects the top **K** results.
- **Dynamic-K Retrieval:** Computes a similarity cutoff relative to the best match and retrieves only chunks above that cutoff, while respecting configurable minimum and maximum limits.

Using semantic embeddings (`bge-m3`) allows the system to retrieve relevant content even when the query uses different words than those appearing in the transcript.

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
| 4 | `RAG.py & RAG_dynamic_K.py` | `embedding.joblib` + user text prompt via stdin |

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
                                     ├───────────────┐
                                     ▼               ▼
                                    RAG.py      RAG_dynamic_K.py
                                    (Top-K)      (Dynamic-K)
                                      │               │
                                    └──────------───────┘ 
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
