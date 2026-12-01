# Semantic Video RAG System

Ask natural-language questions about a collection of videos and find the segments that cover the answer. The system retrieves relevant transcript excerpts and uses them to generate a response with video titles and timestamp ranges.

Run the Python scripts locally with Ollama or upload transcript JSON files to either Google Colab notebook and use Gemini.

## Run the demo in Google Colab

| Notebook | Retrieval method |
| --- | --- |
| [Semantic_Video_RAG_Colab.ipynb](Semantic_Video_RAG_Colab.ipynb) | Ranks Gemini embeddings by cosine similarity with NumPy and selects up to 10 passages using Dynamic-K. |
| [Semantic_Video_RAG_Hybrid_Colab.ipynb](Semantic_Video_RAG_Hybrid_Colab.ipynb) | Uses LangChain to run Chroma semantic search and BM25 keyword search in parallel. Reciprocal rank fusion combines both rankings and selects up to five passages. |

1. Upload either notebook to Google Colab and select a CPU runtime.
2. Add your Gemini API key to Colab **Secrets** as `GEMINI_API_KEY` and grant the notebook access.
3. Run sections 1–4. When section 2 prompts for input, upload the HTML transcript JSON from the [sample transcripts folder](Input%20and%20Output/sample%20json%20from%20video).
4. Run section 5 to ask *What are semantic HTML tags, and where are they explained?* Edit and rerun that section for each new question.

Both notebooks group nearby subtitles into passages of roughly 30 seconds. They use Gemini for embeddings and answer generation, then display the answer alongside the retrieved passages and their timestamps. After a runtime reset, rerun sections 1–4 to rebuild the index.

## Local pipeline

| Stage | Script | Output |
| --- | --- | --- |
| Extract audio with FFmpeg | `process_video.py` | Numbered MP3 files in `Audios/` |
| Translate Hindi speech into English with Whisper `large-v2` | `creating_chunks.py` | Timestamped transcript JSON files in `jsons/` |
| Embed transcript chunks with Ollama's `bge-m3` model | `preprocess_json.py` | A pandas DataFrame saved as `embedding.joblib` |
| Rank chunks by cosine similarity and generate an answer with Ollama's `deepseek-r1` model | `RAG.py` or `RAG_dynamic_K.py` | A console response, `prompt.txt`, and `response.txt` |

## Run the demo locally

The included HTML transcript lets you try indexing and retrieval without processing a video. Run the commands from the repository root.

### 1. Install dependencies and load the models

Install Python and Ollama. Start Ollama if it is not already running. The scripts expect it at `http://localhost:11434`.

```sh
python -m pip install requests numpy pandas scikit-learn joblib
ollama pull bge-m3
ollama pull deepseek-r1
```

### 2. Index the sample transcript

Create a `jsons/` directory and copy the JSON file from the [sample transcripts folder](Input%20and%20Output/sample%20json%20from%20video) into it. Then build the index.

```sh
python preprocess_json.py
```

### 3. Ask a question

```sh
python RAG.py
```

At the prompt, try *What are semantic tags in HTML?* The script prints the retrieved chunks and the generated answer. It also writes the full prompt to `prompt.txt` and the answer to `response.txt` in the repository root. Each query overwrites those two files.

To try adaptive retrieval, run `python RAG_dynamic_K.py` against the same index.

| Script | Retrieval behavior |
| --- | --- |
| `RAG.py` | Takes up to 10 chunks with the highest cosine similarity. |
| `RAG_dynamic_K.py` | Takes the first 3 chunks when available, then adds chunks scoring at least 85% of the best match, up to 10 total. |

## Index your own videos

The video ingestion scripts require FFmpeg on your `PATH` and the `openai-whisper` Python package. Create `Videos/`, `Audios/`, and `jsons/` in the repository root before running ingestion.

To run the full pipeline with the current scripts, first resolve these integration issues in `creating_chunks.py`.

- Use the defined `audios` variable in the loop and use `Audios/` consistently for listing and reading MP3s.
- Map numbered MP3 files such as `1.mp3` to their source video titles. The current title parser expects an underscore in the audio filename, which `process_video.py` does not produce.
- Include a `number` field in each chunk. Both query scripts require it, and the current transcription script omits it.

After making those adjustments, place your source videos in `Videos/` and run the ingestion scripts in order.

```sh
python process_video.py
python creating_chunks.py
python preprocess_json.py
```

You can also supply transcripts directly to either workflow. Save one JSON file per video with a nonempty `chunks` array. Place the files in `jsons/` for the local demo or upload them in section 2 in Colab. Each chunk needs the video identifier (`number`), `title`, `start` and `end` times in seconds, and transcript `text`. The top-level `text` field can hold the full transcript.

```json
{
  "chunks": [
    {
      "number": "11",
      "title": "Semantic Tags in HTML",
      "start": 0.0,
      "end": 3.68,
      "text": "This lesson introduces semantic tags in HTML."
    }
  ],
  "text": "This lesson introduces semantic tags in HTML."
}
```

Run `python preprocess_json.py` whenever you add or change transcripts. The script rebuilds `embedding.joblib` from the JSON files in `jsons/`.

## Additional files

- `read_chunks_demo.py` sends a sample request to Ollama's embedding API.
- `speech_to_text.py` demonstrates Hindi-to-English translation on a single MP3 with Whisper `medium`. Update the audio path before running it.
- [Input and Output](Input%20and%20Output) contains a sample transcript, index, prompt, and response.

## Maintainer

[Sagnik Bhattacharyya (@sagnik-sys)](https://github.com/sagnik-sys) · [Email](mailto:sagnikbhattacharyya3@outlook.com)
