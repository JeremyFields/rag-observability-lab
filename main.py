import time
import mlflow
import torch
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder


def setup_observability() -> list[float]:
    """Configure MLflow with server-first fallback to local file tracking."""
    primary_tracking_uri = "http://localhost:5000"
    fallback_tracking_uri = "file:./mlruns"

    try:
        mlflow.set_tracking_uri(primary_tracking_uri)
        mlflow.set_experiment("RAG_Portfolio_Project")
        print(f"MLflow tracking URI: {primary_tracking_uri}")
    except Exception as e:
        mlflow.set_tracking_uri(fallback_tracking_uri)
        mlflow.set_experiment("RAG_Portfolio_Project")
        print(
            "MLflow server unavailable; falling back to local tracking at "
            f"{fallback_tracking_uri}. ({e})"
        )

    return []


def build_models():
    """Initialize dense/sparse encoders, reranker, and LLM."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initializing models on {device}...")

    dense_embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": device},
    )
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)
    llm = ChatOllama(model="llama3.2:3b", temperature=0)

    return dense_embeddings, sparse_embeddings, reranker, llm


def get_seed_texts() -> list[str]:
    """Seed corpus for this demo."""
    return [
        "The RTX 3060 features 12GB of GDDR6 VRAM.",
        "RAG systems combine retrieval with generation to reduce hallucinations.",
        "Jeremy is building an AI portfolio at the University of Arizona.",
        "A Cross-Encoder reranks results for much higher precision.",
    ]


def build_vector_store(texts, dense_embeddings, sparse_embeddings):
    """Create an in-memory hybrid Qdrant collection."""
    return QdrantVectorStore.from_texts(
        texts=texts,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        path=":memory:",
        collection_name="project_docs",
        retrieval_mode=RetrievalMode.HYBRID,
    )


def build_prompt() -> ChatPromptTemplate:
    """Prompt that enforces context grounding and source citations."""
    return ChatPromptTemplate.from_template(
        """
Use ONLY the following context. Cite sources like [Source 1].
Context: {context}
Question: {question}
"""
    )


def retrieve_candidates(vector_store, query: str, k_initial: int = 10):
    """Fast hybrid retrieval step for recall."""
    return vector_store.similarity_search(query, k=k_initial)


def rerank_candidates(reranker, query: str, docs, k_final: int = 3):
    """Cross-encoder reranking step for precision."""
    if not docs:
        return []

    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)

    for i, doc in enumerate(docs):
        doc.metadata["rerank_score"] = float(scores[i])

    reranked = sorted(docs, key=lambda d: d.metadata["rerank_score"], reverse=True)
    return reranked[:k_final]


def format_context(best_docs) -> str:
    """Format docs into citation-friendly context text."""
    return "\n\n".join(
        [f"Source {i + 1}: {doc.page_content}" for i, doc in enumerate(best_docs)]
    )


def generate_answer(prompt, llm, context_text: str, query: str) -> str:
    """Run the LLM generation stage."""
    chain = prompt | llm
    response = chain.invoke({"context": context_text, "question": query})
    return str(response.content)


def log_retrieved_docs(best_docs):
    """Log retrieved docs as one artifact for easier inspection."""
    joined = "\n".join([f"Doc {i + 1}: {d.page_content}" for i, d in enumerate(best_docs)])
    mlflow.log_text(joined, artifact_file="retrieved_docs.txt")


def log_latency_percentiles(request_latencies: list[float]):
    """Log p50/p95 once enough samples are collected."""
    if len(request_latencies) < 5:
        return
    import numpy as np

    p50 = float(np.percentile(request_latencies, 50) * 1000)
    p95 = float(np.percentile(request_latencies, 95) * 1000)
    mlflow.log_metric("p50_latency_ms", p50)
    mlflow.log_metric("p95_latency_ms", p95)


def ask_ai(query, vector_store, reranker, prompt, llm, request_latencies):
    """Full RAG request path with observability."""
    mlflow.start_run()
    try:
        total_start = time.time()

        retrieval_start = time.time()
        candidates = retrieve_candidates(vector_store, query, k_initial=10)
        best_docs = rerank_candidates(reranker, query, candidates, k_final=3)
        retrieval_time = time.time() - retrieval_start

        mlflow.log_metric("retrieval_latency_ms", retrieval_time * 1000)
        mlflow.log_param("num_docs_retrieved", len(best_docs))
        mlflow.log_param("query", query)
        log_retrieved_docs(best_docs)

        context_text = format_context(best_docs)

        llm_start = time.time()
        answer = generate_answer(prompt, llm, context_text, query)
        llm_time = time.time() - llm_start

        mlflow.log_metric("llm_latency_ms", llm_time * 1000)
        mlflow.log_text(answer, artifact_file="generated_answer.txt")

        total_time = time.time() - total_start
        request_latencies.append(total_time)
        mlflow.log_metric("total_latency_ms", total_time * 1000)
        log_latency_percentiles(request_latencies)

        print(
            f"✓ Retrieval: {retrieval_time * 1000:.0f}ms | "
            f"LLM: {llm_time * 1000:.0f}ms | Total: {total_time * 1000:.0f}ms"
        )

        return answer
    finally:
        mlflow.end_run()


def run_demo():
    """Wire components and run sample queries."""
    request_latencies = setup_observability()

    dense_embeddings, sparse_embeddings, reranker, llm = build_models()
    texts = get_seed_texts()
    vector_store = build_vector_store(texts, dense_embeddings, sparse_embeddings)
    prompt = build_prompt()

    print("Running RAG pipeline with observability...\n")
    queries = [
        "Explain how the reranker and GPU memory work together.",
        "What is RAG and why does it reduce hallucinations?",
        "Tell me about the RTX 3060 VRAM.",
    ]

    for i, query in enumerate(queries, 1):
        print(f"\n[Query {i}/{len(queries)}] {query}")
        answer = ask_ai(query, vector_store, reranker, prompt, llm, request_latencies)
        print(f"Answer: {answer[:100]}...")

    print("\nAll queries tracked in MLflow!")
    print("View results: mlflow ui --host 127.0.0.1 --port 5000")


if __name__ == "__main__":
    run_demo()