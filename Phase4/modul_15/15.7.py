# 15.7 End-to-End RAG Pipeline
import os
import re
import json
from dataclasses import dataclass
import chromadb
from openai import OpenAI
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
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


def fixed_char_chunk(text: str, doc_id: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(Chunk(text=text[start:end], doc_id=doc_id, chunk_index=idx, char_start=start, char_end=end))
        idx += 1
        start += chunk_size - overlap
    return chunks


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: list[str] | None = None,
) -> list[Chunk]:
    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def _split(t: str, seps: list[str]) -> list[str]:
        if not seps or len(t) <= chunk_size:
            return [t]
        sep = seps[0]
        parts = t.split(sep) if sep else list(t)
        result: list[str] = []
        current = ""
        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) > chunk_size and current:
                result.append(current)
                current = part
            else:
                current = candidate
        if current:
            result.append(current)
        final: list[str] = []
        for chunk in result:
            if len(chunk) > chunk_size:
                final.extend(_split(chunk, seps[1:]))
            else:
                final.append(chunk)
        return final

    raw_chunks = _split(text, separators)
    chunks_with_overlap: list[str] = []
    for i, chunk in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev = raw_chunks[i - 1]
            suffix = prev[-overlap:] if len(prev) > overlap else prev
            chunk = suffix + chunk
        chunks_with_overlap.append(chunk)

    return [
        Chunk(text=c, doc_id=doc_id, chunk_index=i, char_start=0, char_end=len(c))
        for i, c in enumerate(chunks_with_overlap)
    ]


def sentence_chunk(
    text: str,
    doc_id: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks = []
    step = max(1, sentences_per_chunk - overlap_sentences)
    for i in range(0, len(sentences), step):
        batch = sentences[i : i + sentences_per_chunk]
        text_chunk = " ".join(batch)
        chunks.append(
            Chunk(
                text=text_chunk,
                doc_id=doc_id,
                chunk_index=len(chunks),
                char_start=0,
                char_end=len(text_chunk),
            )
        )
    return chunks


class RAGIndexer:
    def __init__(self, collection_name: str, persist_dir: str = "./rag_index_db"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: list[Chunk], extra_metadata: dict | None = None) -> None:
        new_chunks = []
        for chunk in chunks:
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            existing = self._collection.get(ids=[chunk_id])
            if not existing["ids"]:
                new_chunks.append((chunk_id, chunk))
        if not new_chunks:
            print("All chunks already indexed.")
            return
        texts = [c.text for _, c in new_chunks]
        embeddings = embed_texts(texts)
        ids = [cid for cid, _ in new_chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
                **(extra_metadata or {}),
            }
            for _, c in new_chunks
        ]
        self._collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
        print(f"Indexed {len(new_chunks)} new chunks. Total: {self._collection.count()}")


class RAGRetriever:
    def __init__(self, collection):
        self._collection = collection

    def retrieve(self, query: str, k: int = 5, metadata_filter: dict | None = None) -> list[RetrievedChunk]:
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


@dataclass
class RAGPromptBuilder:
    system_template: str = """You are a helpful assistant. Answer the user's question
using ONLY the provided context. If the context does not contain enough information
to answer, say "I don't have enough information to answer that."
Do not make up facts. Do not use knowledge outside the provided context."""
    max_context_chars: int = 8000

    def build(self, query: str, chunks: list[RetrievedChunk], min_score: float = 0.3) -> tuple[str, str]:
        relevant = [c for c in chunks if c.score >= min_score]
        if not relevant:
            context = "No relevant context found."
        else:
            context_parts = []
            total_chars = 0
            for i, chunk in enumerate(relevant):
                source_label = f"[Source {i+1}: {chunk.doc_id}, chunk {chunk.chunk_index}]"
                block = f"{source_label}\n{chunk.text}"
                if total_chars + len(block) > self.max_context_chars:
                    break
                context_parts.append(block)
                total_chars += len(block)
            context = "\n\n---\n\n".join(context_parts)
        user_message = f"""Context:
{context}

Question: {query}"""
        return self.system_template, user_message


def llm_rerank(query: str, chunks: list[RetrievedChunk], top_k: int = 3) -> list[RetrievedChunk]:
    if not chunks:
        return []
    candidate_texts = "\n\n".join(f"[Candidate {i+1}]\n{chunk.text}" for i, chunk in enumerate(chunks))
    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON object with a "scores" array of integers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: {{"scores": [score1, score2, ...]}}"""
    response = openai_client.chat.completions.create(
        model="qwen2.5:3b",
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )
    try:
        raw = json.loads(response.choices[0].message.content)
        scores = raw if isinstance(raw, list) else list(raw.values())[0]
        scores = [float(s) for s in scores]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return chunks[:top_k]
    scored = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0
        reranked.append(chunk)
    return reranked


def retrieve_and_rerank(
    query: str,
    retriever: "RAGRetriever",
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


class RAGPipeline:
    """Complete RAG pipeline: index -> retrieve -> rerank -> generate."""

    def __init__(
        self,
        indexer: "RAGIndexer",
        retriever: "RAGRetriever",
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "qwen2.5:3b",
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate
        response = openai_client.chat.completions.create(
            model=model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [{"doc_id": c.doc_id, "score": c.score} for c in chunks],
            "chunks_used": len(chunks),
        }


if __name__ == "__main__":
    indexer = RAGIndexer(collection_name="rag_pipeline_demo", persist_dir="./rag_index_db")
    retriever = RAGRetriever(indexer._collection)
    pipeline = RAGPipeline(indexer=indexer, retriever=retriever, use_reranking=True)
    pipeline.add_documents(
        texts=[
            "RAG combines a retriever and a generator to ground LLM responses in external documents.",
            "Chunk overlap of 10-15 percent preserves context across chunk boundaries.",
        ],
        doc_ids=["rag_overview", "chunking_tips"],
    )
    res = pipeline.query("Why is chunk overlap useful in RAG?")
    print("Answer:", res["answer"])
    print("Sources:", res["sources"])
