# RAG Portfolio Project

A hands-on Retrieval-Augmented Generation (RAG) project built to learn and demonstrate:

- Hybrid retrieval (dense + sparse)
- Cross-encoder reranking
- LLM answer generation with citations
- MLflow observability and experiment tracking
- Reproducible Python environments with `uv`

This repo is intentionally iterative and will continue evolving from a seed-text prototype to a production-style retrieval pipeline with real documents and evaluation.

---

## Why I Built This

As a data science student, I wanted a project that goes beyond a basic chatbot and focuses on **retrieval quality + measurement**.  
This project helps me practice:

- Information retrieval fundamentals
- LLM system design
- Experiment tracking and debugging with MLflow
- Performance analysis (retrieval/LLM/total latency, p50/p95)
- Dependency management and reproducibility

---

## Current Pipeline

1. **Dense embeddings** with `BAAI/bge-small-en-v1.5`
2. **Sparse embeddings** with BM25-style `FastEmbedSparse` (`Qdrant/bm25`)
3. **Hybrid retrieval** in Qdrant (`RetrievalMode.HYBRID`)
4. **Cross-encoder reranking** with `cross-encoder/ms-marco-MiniLM-L-6-v2`
5. **Answer generation** via Ollama (`llama3.2:3b`)
6. **MLflow tracking** for:
   - retrieval latency
   - llm latency
   - total latency
   - query params
   - retrieved docs artifact
   - generated answer artifact

---

## Project Structure

- `main.py` - end-to-end RAG pipeline
- `pyproject.toml` - dependency constraints and project config
- `uv.lock` - exact resolved environment
- `mlartifacts/` - MLflow artifacts from runs (gitignored)

---

## Setup

### 1. Create and sync environment

```bash
uv sync
```

### 2. Activate virtual environment

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS (bash/zsh):

```bash
source .venv/bin/activate
```

### 3. (Optional) Set Hugging Face token

This helps with higher rate limits and faster model downloads.

Windows (PowerShell):

```powershell
$env:HF_TOKEN="your_token_here"
```

Linux/macOS (bash/zsh):

```bash
export HF_TOKEN="your_token_here"
```

### 4. (Optional) Start MLflow tracking server

```bash
mlflow server --host 127.0.0.1 --port 5000
```

If the server is not running, the script automatically falls back to local tracking at `./mlruns`.

### 5. Ensure Ollama is running

This project uses a local Ollama model (`llama3.2:3b`), so Ollama must be installed and running.

### 6. Run the pipeline

```bash
python main.py
```

---

## Cross-Platform Notes

- This project works on both Windows and Linux.
- `uv.lock` helps keep dependencies reproducible across machines.
- CUDA-enabled `torch` depends on GPU driver and platform compatibility.
- If CUDA is unavailable, PyTorch will run on CPU.

---

## MLflow Notes

- `main.py` first tries `http://localhost:5000`.
- If the MLflow server is unavailable, it automatically falls back to `file:./mlruns`.
- You can still start the server for centralized UI and easier run comparison.