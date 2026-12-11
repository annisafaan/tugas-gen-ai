# 19.6 RAG Endpoint (src/routers/rag.py)
from fastapi import APIRouter, Request, HTTPException
import time
import asyncio
from src.models.requests import RAGRequest
from src.models.responses import RAGResponse

router = APIRouter()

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


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(request: RAGRequest, req: Request) -> RAGResponse:
    start = time.perf_counter()
    client = req.app.state.openai

    # 1. Embed query locally with nomic-embed-text
    q_vectors = await asyncio.to_thread(embed_texts, [request.query])
    q_vector = q_vectors[0]

    # 2. Retrieve from ChromaDB (stored in app state)
    collection = getattr(req.app.state, "chroma_collections", {}).get(
        request.collection_name
    )
    if collection is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' not found.",
        )

    query_kwargs: dict = {
        "query_embeddings": [q_vector],
        "n_results": min(request.k, collection.count()),
        "include": ["documents", "distances", "metadatas"],
    }
    if request.metadata_filter:
        query_kwargs["where"] = request.metadata_filter

    results = collection.query(**query_kwargs)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    if not chunks:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    # 3. Build context
    context = "\n\n---\n\n".join(
        f"[Source: {m.get('source', 'unknown')}]\n{chunk}"
        for chunk, m in zip(chunks, metas)
    )

    # 4. Generate
    response = await client.chat.completions.create(
        model=request.model,
        max_tokens=1024,
        messages=[
            {
                "role": "system",
                "content": """Answer the question using ONLY the provided context.
If the context is insufficient, say so clearly. Do not hallucinate.""",
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.query}"},
        ],
    )

    sources = [
        {"text": chunk[:100], "score": round(1 - dist / 2, 4), **meta}
        for chunk, dist, meta in zip(chunks, dists, metas)
    ]

    return RAGResponse(
        answer=response.choices[0].message.content or "",
        sources=sources,
        chunks_used=len(chunks),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


@router.post("/rag/index")
async def index_documents(req: Request, body: dict) -> dict:
    """
    Index documents into a named collection.
    Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}
    """
    collection_name = body.get("collection_name", "default")
    documents = body.get("documents", [])
    if not documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    # Lazy-init ChromaDB collections in app state
    if not hasattr(req.app.state, "chroma_collections"):
        import chromadb
        req.app.state.chroma_client = chromadb.Client()
        req.app.state.chroma_collections = {}

    if collection_name not in req.app.state.chroma_collections:
        req.app.state.chroma_collections[collection_name] = (
            req.app.state.chroma_client.get_or_create_collection(
                collection_name, metadata={"hnsw:space": "cosine"}
            )
        )

    col = req.app.state.chroma_collections[collection_name]
    texts = [d["text"] for d in documents]
    metas = [d.get("metadata", {}) for d in documents]

    # Embed in batch locally
    embeddings = await asyncio.to_thread(embed_texts, texts)

    col.add(
        ids=[f"{collection_name}_{i}_{hash(t) % 10**8}" for i, t in enumerate(texts)],
        documents=texts,
        embeddings=embeddings,
        metadatas=metas,
    )
    return {"indexed": len(documents), "collection": collection_name, "total": col.count()}
