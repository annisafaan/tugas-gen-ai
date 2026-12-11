# 16.5 Multi-Hop Reasoning
import os
import json
from dataclasses import dataclass
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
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

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        q_embedding = embed_texts([query])[0]
        results = self._collection.query(
            query_embeddings=[q_embedding],
            n_results=min(k, self._collection.count()),
            include=["documents", "distances", "metadatas"],
        )
        chunks = [
            RetrievedChunk(
                text=t,
                doc_id=m.get("doc_id", ""),
                chunk_index=m.get("chunk_index", 0),
                score=round(1 - (d / 2), 4),
                metadata=m,
            )
            for t, d, m in zip(
                results["documents"][0],
                results["distances"][0],
                results["metadatas"][0],
            )
        ]
        return sorted(chunks, key=lambda c: c.score, reverse=True)


def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
) -> dict:
    """
    After a first retrieval round, ask the LLM if additional queries
    are needed to fully answer the question.
    """
    response = client.chat.completions.create(
        model="qwen2.5:3b",
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.
Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )
    return json.loads(response.choices[0].message.content)


def multi_hop_rag(
    question: str,
    retriever: "RAGRetriever",
    max_hops: int = 3,
    k_per_hop: int = 3,
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.
    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)

        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],  # truncate for the check
            answer_so_far="[not yet generated]",
        )

        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break

        next_query = check["follow_up_queries"][0]
        queries_used.append(next_query)
        print(f" Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


if __name__ == "__main__":
    import chromadb

    chroma = chromadb.Client()
    col = chroma.get_or_create_collection("multihop_demo", metadata={"hnsw:space": "cosine"})
    docs = [
        "Project Atlas uses AuroraDB as its primary storage engine.",
        "AuroraDB requires TLS 1.3 and port 5439 for all client connections.",
    ]
    col.add(
        ids=["c1", "c2"],
        documents=docs,
        embeddings=embed_texts(docs),
        metadatas=[{"doc_id": "arch", "chunk_index": 0}, {"doc_id": "auroradb", "chunk_index": 0}],
    )
    out = multi_hop_rag("Which TLS version is required by Project Atlas's primary database?", RAGRetriever(col), max_hops=2, k_per_hop=1)
    print("Hops:", out["hops"], "Queries:", out["queries_used"])
