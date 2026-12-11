from dataclasses import dataclass
import urllib.request
import json
import chromadb


# ── 1. Local Embedding via Ollama API (Harus sama dengan 15.3.py) ────────────
def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> list[list[float]]:
    """Embed a list of texts locally using Ollama's /api/embed endpoint."""
    BATCH_SIZE = 50
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        payload = json.dumps({"model": model, "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                all_embeddings.extend(data["embeddings"])
        except urllib.error.HTTPError as e:
            if e.code == 404 and model != "qwen2.5:1.5b":
                return embed_texts(texts, model="qwen2.5:1.5b", base_url=base_url)
            raise

    return all_embeddings


# ── 2. Struktur Data & Class Retriever (Sesuai Modul 15.4) ───────────────────
@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(similarity, 4),
                    metadata=meta,
                )
            )

        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ── 3. Pengujian Retrieval Pipeline ──────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 15.4 - THE RETRIEVAL PIPELINE (LOCAL)")
    print("=" * 60)

    # Membuka database ChromaDB yang sudah diisi oleh 15.3.py
    client = chromadb.PersistentClient(path="./rag_index_db")
    collection = client.get_or_create_collection(
        name="rag_fundamentals",
        metadata={"hnsw:space": "cosine"},
    )

    print(f"Total chunk tersedia di koleksi: {collection.count()}")

    retriever = RAGRetriever(collection)
    query_text = "Where are dense vectors stored for cosine search?"
    hits = retriever.retrieve(
        query=query_text,
        k=3,
        metadata_filter={"source": "modul_15"},
    )

    print(f"\nQuery: '{query_text}'\n")
    for hit in hits:
        print(f"Score: {hit.score} | Doc: {hit.doc_id} (Chunk #{hit.chunk_index})")
        print(f"Text : {hit.text}")
        print("-" * 50)