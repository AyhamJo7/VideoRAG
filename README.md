<div align="center">

<img src=".github/assets/banner.png" alt="VideoRAG" width="800" />

# VideoRAG

**Ask questions about your videos. Get answers with the exact moment they were said or shown.**

Videos are cut into overlapping segments, transcribed with Whisper, embedded with CLIP (what the
frames look like) and a text model (what is said), and searched together in Milvus. An LLM answers
from the retrieved segments and cites them with timestamps.

[![CI](https://github.com/AyhamJo7/VideoRAG/actions/workflows/ci.yaml/badge.svg)](https://github.com/AyhamJo7/VideoRAG/actions/workflows/ci.yaml)
[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Vector DB: Milvus](https://img.shields.io/badge/vector%20db-Milvus-00a1ea.svg)](https://milvus.io)

[How it works](#how-it-works) · [Quickstart](#quickstart) · [Configuration](#configuration) · [Python API](#python-api) · [Evaluation](#evaluation) · [Limitations](#limitations)

</div>

---

## How it works

```mermaid
flowchart LR
    V[("Videos<br/>data/videos")] --> C["Chunk<br/>30 s segments, 5 s overlap"]
    C --> K["Keyframes<br/>2 per second"]
    C --> W["Whisper<br/>transcript per segment"]
    K --> CE["CLIP image<br/>embedding"]
    W --> TE["Sentence-transformers<br/>text embedding"]
    CE --> M[("Milvus<br/>one row per segment")]
    TE --> M
    Q([Question]) --> QE["Encode with CLIP text<br/>and the text model"]
    QE --> H["Hybrid search<br/>weighted CLIP + text scores"]
    M --> H
    H --> G["LLM answer from the<br/>retrieved segments"]
    G --> UI["Streamlit UI<br/>answer, timestamps, keyframes"]
```

1. **Chunk** ([`io/chunking.py`](src/videorag/io/chunking.py)) each video into overlapping
   time segments (`CHUNK_LENGTH_SEC`, `CHUNK_OVERLAP_SEC`).
2. **Keyframes** ([`vision/keyframes.py`](src/videorag/vision/keyframes.py)): sample frames at
   `KEYFRAME_SAMPLE_RATE` per second and embed them with
   [CLIP](src/videorag/vision/clip_embedder.py).
3. **Transcribe** ([`asr/whisper_transcriber.py`](src/videorag/asr/whisper_transcriber.py)) with
   Whisper and embed the transcript with
   [sentence-transformers](src/videorag/text/embedder.py).
4. **Index** both embeddings per segment in [Milvus](src/videorag/index/milvus_client.py).
5. **Retrieve** with `search_hybrid`: the question is encoded by CLIP's text tower (to match
   visuals) and by the text model (to match speech); the two similarity scores are combined with
   `CLIP_WEIGHT` and `TEXT_WEIGHT`, normalised to sum to one.
6. **Answer** ([`rag/generator.py`](src/videorag/rag/generator.py)): the top segments are put in a
   prompt and OpenAI or Anthropic generates an answer grounded in them.

## Quickstart

Requires Python 3.11, [ffmpeg](https://ffmpeg.org), Docker (for Milvus) and an OpenAI or
Anthropic API key.

```bash
git clone https://github.com/AyhamJo7/VideoRAG.git
cd VideoRAG
make setup                  # venv, editable install with dev extras, pre-commit hooks
cp .env.example .env        # set OPENAI_API_KEY or ANTHROPIC_API_KEY and LLM_PROVIDER

make up                     # start Milvus (with etcd and MinIO) through compose.yaml
```

Put videos you have the right to use in `data/videos/` (MP4, AVI, MKV, MOV, WEBM), or fetch the
demo set with `make ingest`. Then:

```bash
make embed                  # chunk, keyframes, transcribe, embed  (scripts/process_videos.py)
make index                  # insert into Milvus                    (scripts/build_index.py)
make ui                     # Streamlit on http://localhost:8501
```

Try: *"Find where the lecture explains backpropagation"*, *"Show clips about data
preprocessing"*, *"When does the speaker discuss ethical AI?"*

## Make targets

| Target | What it does |
| --- | --- |
| `setup` | Create `venv`, install `.[dev]`, install pre-commit hooks |
| `ingest` | Download the demo videos (`scripts/download_demo_data.py`) |
| `embed` | Full processing pipeline (`scripts/process_videos.py`) |
| `index` | Build the Milvus index (`scripts/build_index.py`) |
| `ui` | Launch the Streamlit app |
| `up` / `down` / `logs` | Start, stop and follow the Milvus stack |
| `test` / `lint` / `format` | pytest; ruff and mypy; black and isort |

## Configuration

Settings are read from `.env` ([`config/settings.py`](src/videorag/config/settings.py), validated
with pydantic). The ones you will touch most:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CHUNK_LENGTH_SEC` / `CHUNK_OVERLAP_SEC` | 30 / 5 | Segment length and overlap (5 to 300 s / 0 to 60 s) |
| `KEYFRAME_SAMPLE_RATE` | 2.0 | Keyframes per second |
| `CLIP_MODEL` | `openai/clip-vit-base-patch32` | Visual and text-to-image embeddings |
| `TEXT_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Transcript embeddings |
| `WHISPER_MODEL`, `WHISPER_DEVICE` | `base`, `cpu` | Transcription model and device |
| `TOP_K` | 5 | Segments retrieved per question |
| `CLIP_WEIGHT` / `TEXT_WEIGHT` | 0.5 / 0.5 | Balance between visual and spoken matches |
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `MILVUS_HOST`, `MILVUS_PORT` | `localhost`, `19530` | Milvus connection |

If answers miss visual content, raise `CLIP_WEIGHT`; if they miss what was said, raise
`TEXT_WEIGHT`.

## Python API

```python
from videorag.index.milvus_client import MilvusClient
from videorag.rag.pipeline import VideoRAGPipeline
from videorag.text.embedder import TextEmbedder
from videorag.vision.clip_embedder import CLIPEmbedder

milvus = MilvusClient()
milvus.collection = milvus.create_collection()
milvus.load_collection()

pipeline = VideoRAGPipeline(
    milvus_client=milvus,
    text_embedder=TextEmbedder(),
    clip_embedder=CLIPEmbedder(),
)

result = pipeline.query("Find lectures about neural networks", top_k=5, generate_answer=True)
print(result["answer"])
for chunk in result["chunks"]:
    print(f"{chunk['video_id']} @ {chunk['start_time']:.1f}s: {chunk['transcript'][:100]}")
```

`pipeline.retrieve(query, use_clip=..., use_text=...)` returns the segments without calling an LLM,
and either modality can be switched off.

## Evaluation

[`eval/metrics.py`](src/videorag/eval/metrics.py) implements **Hit@K**, **Precision@K**,
**Recall@K** and **MRR**, covered by [`tests/test_metrics.py`](tests/test_metrics.py). There is no
labelled benchmark set in the repository and no published results yet.

## Repository layout

```text
src/videorag/
├── io/        video reading and time-based chunking
├── vision/    keyframe extraction and CLIP embeddings
├── asr/       Whisper transcription
├── text/      transcript and query embeddings
├── index/     Milvus schema and client (hybrid search)
├── rag/       retrieval pipeline and grounded answer generation
├── ui/        Streamlit app
├── eval/      retrieval metrics
├── config/    pydantic settings
└── utils/     logging and paths
scripts/       download_demo_data.py, process_videos.py, build_index.py
compose.yaml   Milvus, etcd and MinIO
docker/        application Dockerfile
tests/         chunking and metrics tests
```

## Limitations

- **Spoken language only through Whisper.** There is no speaker diarization; every segment's
  transcript is a single stream.
- **Extra services to run.** Milvus runs in Docker together with etcd and MinIO.
- **Costs and keys.** Answers call a paid LLM API; retrieval alone does not.
- **Rights.** Only process videos you are allowed to use, and keep API keys in `.env`.
- **Tests are light.** Chunking and metrics are tested; the pipeline, Milvus client and UI are not.

## Development

```bash
make test       # pytest
make lint       # ruff and mypy
make format     # black and isort
```

CI runs black, isort, ruff and pytest on every push and pull request (mypy is currently
non-blocking). See [CONTRIBUTING.md](CONTRIBUTING.md) and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Citation

```bibtex
@software{videorag,
  author = {AyhamJo7},
  title  = {VideoRAG: Multimodal Retrieval-Augmented Generation over Video Corpora},
  url    = {https://github.com/AyhamJo7/VideoRAG}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

[OpenAI CLIP](https://github.com/openai/CLIP) ·
[OpenAI Whisper](https://github.com/openai/whisper) · [Milvus](https://milvus.io) ·
[Sentence Transformers](https://www.sbert.net) · [Streamlit](https://streamlit.io)
