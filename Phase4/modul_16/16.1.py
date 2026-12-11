# 16.1 HyDE - Hypothetical Document Embeddings
import os
from dataclasses import dataclass
from openai import OpenAI
import numpy as np
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY", "ollama"),
    base_url=os.environ.get("OPENAI_API_BASE", "http://localhost:11434/v1"),
)

def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    ollama_url: str = "http://localhost:11434",
) -> list[list[float]]:
    """Embed a list of texts using local Ollama /api/embed endpoint."""
    import json, urllib.request, urllib.error
    BATCH_SIZE = 50
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        payload = json.dumps({"model": model, "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            f"{ollama_url}/api/embed",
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
                return embed_texts(texts, model="qwen2.5:1.5b", ollama_url=ollama_url)
            raise
    return all_embeddings


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    def __init__(self, collection):
        self._collection = collection


def generate_hypothetical_document(query: str) -> str:
    """
    Ask the LLM to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = openai_client.chat.completions.create(
        model="qwen2.5:3b",
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content.""",
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content


def hyde_retrieve(
    query: str,
    retriever: "RAGRetriever",
    k: int = 5,
    use_both: bool = True,
) -> list["RetrievedChunk"]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    # Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:100]}...")

    # Embed hypothesis for retrieval
    h_embedding = embed_texts([hypothesis])[0]
    q_embedding = embed_texts([query])[0]

    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding],
        n_results=k,
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}_{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4),
                    metadata=meta,
                )
            )

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding],
            n_results=k,
            include=["documents", "distances", "metadatas"],
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}_{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        doc_id=meta.get("doc_id", ""),
                        chunk_index=meta.get("chunk_index", 0),
                        score=round(1 - dist / 2, 4),
                        metadata=meta,
                    )
                )

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


if __name__ == "__main__":
    import chromadb

    chroma = chromadb.Client()
    col = chroma.get_or_create_collection("hyde_demo", metadata={"hnsw:space": "cosine"})
    docs = [
        "HyDE generates a hypothetical answer document and embeds it so query vectors align with document vectors.",
        "BM25 scores documents using term frequency and inverse document frequency.",
    ]
    col.add(
        ids=["d1", "d2"],
        documents=docs,
        embeddings=embed_texts(docs),
        metadatas=[{"doc_id": "hyde_doc", "chunk_index": 0}, {"doc_id": "bm25_doc", "chunk_index": 0}],
    )
    results = hyde_retrieve("Why does embedding short queries struggle against long docs?", RAGRetriever(col), k=2)
    for r in results:
        print(f"[{r.score}] {r.doc_id}: {r.text}")
