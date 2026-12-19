from pathlib import Path


PAGE_W, PAGE_H = 842, 595
OUT = Path(__file__).with_name("enterprise_rag_architecture.pdf")


def esc(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def txt(x: float, y: float, value: str, size: int = 9, bold: bool = False) -> str:
    font = "/F2" if bold else "/F1"
    return f"BT {font} {size} Tf {x:.1f} {y:.1f} Td ({esc(value)}) Tj ET\n"


def line(x1: float, y1: float, x2: float, y2: float, color: str = "0.35 0.40 0.48") -> str:
    return f"{color} RG 1 w {x1:.1f} {y1:.1f} m {x2:.1f} {y2:.1f} l S\n"


def arrow(x1: float, y1: float, x2: float, y2: float, label: str | None = None) -> str:
    result = line(x1, y1, x2, y2, "0.25 0.32 0.42")
    if x2 >= x1:
        result += f"0.25 0.32 0.42 rg {x2:.1f} {y2:.1f} m {x2 - 7:.1f} {y2 + 4:.1f} l {x2 - 7:.1f} {y2 - 4:.1f} l h f\n"
    else:
        result += f"0.25 0.32 0.42 rg {x2:.1f} {y2:.1f} m {x2 + 7:.1f} {y2 + 4:.1f} l {x2 + 7:.1f} {y2 - 4:.1f} l h f\n"
    if label:
        result += txt((x1 + x2) / 2 - len(label) * 2.1, (y1 + y2) / 2 + 5, label, 7)
    return result


def box(x: float, y: float, w: float, h: float, title: str, rows: list[str], fill: str = "0.93 0.95 0.98", accent: str = "0.20 0.38 0.65") -> str:
    result = f"{fill} rg {x:.1f} {y:.1f} {w:.1f} {h:.1f} re f\n"
    result += f"{accent} RG 1.2 w {x:.1f} {y:.1f} {w:.1f} {h:.1f} re S\n"
    result += f"{accent} rg {x:.1f} {y + h - 20:.1f} {w:.1f} 20 re f\n"
    result += txt(x + 7, y + h - 14, title, 9, True)
    cursor = y + h - 34
    for row in rows:
        result += txt(x + 7, cursor, row, 7)
        cursor -= 12
    return result


def header(title: str, subtitle: str) -> str:
    return txt(28, 562, title, 18, True) + txt(28, 544, subtitle, 9)


def page_one() -> str:
    c = header("Enterprise RAG - Current Architecture", "Implemented through hybrid retrieval and cross-encoder reranking; RetrievalService remains the next step.")
    c += box(28, 448, 184, 72, "API / APP LIFECYCLE", ["FastAPI.create_app(settings)", "rag_lifespan(app)", "constructs shared models + clients", "app.state: embedders, store, retriever, reranker"], "0.94 0.96 1.00", "0.18 0.40 0.72")
    c += box(244, 448, 184, 72, "INGESTION", ["IngestionService.ingest(path)", "ParserFactory.get_parser(ext)", "DocumentParser.parse(path)", "returns IngestionResult -> ParsedDocument"], "0.94 0.98 0.95", "0.18 0.52 0.32")
    c += box(460, 448, 160, 72, "CHUNKING", ["TextChunker.split(document)", "RecursiveTextChunker", "returns list[DocumentChunk]", "preserves source metadata"], "0.98 0.96 0.90", "0.65 0.42 0.12")
    c += box(652, 448, 162, 72, "INDEXING", ["IndexingService", "index_document(document)", "dense + sparse embeddings", "upsert_chunks(...)"], "0.98 0.94 0.94", "0.62 0.20 0.25")
    c += arrow(212, 484, 244, 484, "startup") + arrow(428, 484, 460, 484, "document") + arrow(620, 484, 652, 484, "chunks")

    c += box(28, 330, 184, 88, "DENSE EMBEDDING", ["EmbedDocuments.embed_documents", "EmbedQuery.embed_query", "SentenceTransformerEmbedder", "returns list[list[float]]", "model: all-MiniLM-L6-v2"], "0.94 0.96 1.00", "0.18 0.40 0.72")
    c += box(244, 330, 184, 88, "SPARSE EMBEDDING", ["ISparseEmbeddingModel", "BM25Embedder", "embed_documents / embed_query", "returns SparseEmbedding", "model: Qdrant/bm25"], "0.94 0.98 0.95", "0.18 0.52 0.32")
    c += box(460, 330, 160, 88, "QDRANT STORE", ["QdrantVectorStore", "named vectors: dense + sparse", "upsert_chunks", "dense_search / sparse_search", "hybrid_search -> RRF"], "0.98 0.96 0.90", "0.65 0.42 0.12")
    c += box(652, 330, 162, 88, "HYBRID POINT", ["one point per chunk", "dense vector", "sparse vector", "DocumentChunk payload", "point UUIDv5"], "0.98 0.94 0.94", "0.62 0.20 0.25")
    c += arrow(120, 448, 120, 418, "index") + arrow(336, 448, 336, 418, "index") + arrow(540, 448, 540, 418, "index") + arrow(733, 448, 733, 418, "write")
    c += arrow(212, 374, 460, 374, "dense") + arrow(428, 374, 460, 374, "sparse") + arrow(620, 374, 652, 374, "stored")

    c += box(28, 190, 184, 92, "QUERY EMBEDDING", ["QdrantRetriever.search", "dense_embedder.embed_query", "sparse_embedder.embed_query", "same query -> two representations"], "0.94 0.96 1.00", "0.18 0.40 0.72")
    c += box(244, 190, 184, 92, "HYBRID RETRIEVER", ["QdrantRetriever", "dense_search", "sparse_search", "search -> hybrid RRF candidates", "returns RetrievalResult"], "0.94 0.98 0.95", "0.18 0.52 0.32")
    c += box(460, 190, 160, 92, "RERANKER", ["IReranker", "CrossEncoderReranker", "score_pairs", "rerank(query, results, top_k)", "returns scored candidates"], "0.98 0.96 0.90", "0.65 0.42 0.12")
    c += box(652, 190, 162, 92, "CURRENT NEXT STEP", ["RetrievalService", "currently placeholder", "will orchestrate retriever", "then reranker and final top-K", "returns RetrievalResponse"], "0.98 0.94 0.94", "0.62 0.20 0.25")
    c += arrow(120, 330, 120, 282, "query") + arrow(336, 330, 336, 282, "query") + arrow(540, 330, 540, 282, "query")
    c += arrow(212, 236, 244, 236, "embeddings") + arrow(428, 236, 460, 236, "candidates") + arrow(620, 236, 652, 236, "final API")
    c += txt(28, 145, "Solid arrows show implemented calls. The dashed/future orchestration boundary is represented by the CURRENT NEXT STEP box.", 8)
    return c


def page_two() -> str:
    c = header("Contracts, inheritance, and schema boundaries", "Interfaces define replaceable components; Pydantic schemas define data crossing module boundaries.")
    c += box(28, 392, 184, 118, "EMBEDDING INTERFACES", ["EmbedDocuments (ABC)", "  embed_documents(list[str])", "  -> list[list[float]]", "EmbedQuery (ABC)", "  embed_query(str)", "  -> list[float]", "ISparseEmbeddingModel (ABC)", "  -> SparseEmbedding"], "0.94 0.96 1.00", "0.18 0.40 0.72")
    c += box(244, 392, 184, 118, "IMPLEMENTATIONS", ["SentenceTransformerEmbedder", "  inherits EmbedDocuments", "  inherits EmbedQuery", "BM25Embedder", "  inherits ISparseEmbeddingModel", "CrossEncoderReranker", "  inherits IReranker"], "0.94 0.98 0.95", "0.18 0.52 0.32")
    c += box(460, 392, 160, 118, "EMBED SCHEMAS", ["SparseEmbedding", "  indices: list[int]", "  values: list[float]", "equal lengths", "unique nonnegative indices", "finite values"], "0.98 0.96 0.90", "0.65 0.42 0.12")
    c += box(652, 392, 162, 118, "RERANK CONTRACT", ["IReranker (ABC)", "score_pairs(pairs)", " -> list[float]", "rerank(query, results, top_k)", " -> list[RetrievalResult]"], "0.98 0.94 0.94", "0.62 0.20 0.25")
    c += arrow(212, 450, 244, 450, "implemented by") + arrow(428, 450, 460, 450, "uses") + arrow(620, 450, 652, 450, "scores")

    c += box(28, 238, 184, 112, "INGESTION / CHUNK SCHEMAS", ["ParsedDocument", "  document_id, content", "  DocumentMetadata", "DocumentChunk", "  chunk_id, document_id", "  content, chunk_index", "  ChunkMetadata"], "0.94 0.96 1.00", "0.18 0.40 0.72")
    c += box(244, 238, 184, 112, "VECTOR STORE SCHEMAS", ["VectorSearchResult", "  id, score, payload", "HybridSearchResult", "  id, score, payload", "raw Qdrant boundary", "no stored vectors returned"], "0.94 0.98 0.95", "0.18 0.52 0.32")
    c += box(460, 238, 160, 112, "RETRIEVAL SCHEMAS", ["RetrievedChunk (legacy)", "  id, text, score", "RetrievalResult", "  chunk_id, document_id", "  content, score", "  fusion/rerank scores"], "0.98 0.96 0.90", "0.65 0.42 0.12")
    c += box(652, 238, 162, 112, "FUTURE RESPONSE", ["RetrievalResponse", "  query", "  results", "  total_results", "  strategy", "  latency_ms"], "0.98 0.94 0.94", "0.62 0.20 0.25")
    c += arrow(212, 294, 244, 294, "payload") + arrow(428, 294, 460, 294, "format") + arrow(620, 294, 652, 294, "orchestrate")

    c += txt(28, 185, "Inheritance map", 11, True)
    c += txt(42, 164, "EmbedDocuments  <|--  SentenceTransformerEmbedder", 9)
    c += txt(42, 148, "EmbedQuery      <|--  SentenceTransformerEmbedder", 9)
    c += txt(42, 132, "ISparseEmbeddingModel  <|--  BM25Embedder", 9)
    c += txt(42, 116, "ITextRetriever  <|--  QdrantRetriever", 9)
    c += txt(42, 100, "IReranker       <|--  CrossEncoderReranker", 9)
    c += txt(450, 164, "Data flow", 11, True)
    c += txt(450, 148, "ParsedDocument -> DocumentChunk -> embeddings + payload", 9)
    c += txt(450, 132, "Qdrant raw result -> RetrievalResult -> reranked RetrievalResult", 9)
    c += txt(450, 116, "RetrievalService is intentionally not implemented in this snapshot.", 9)
    return c


def page_three() -> str:
    c = header("Indexing sequence", "One chunk becomes one Qdrant point containing two named vector representations and one payload.")
    steps = [
        ("1", "IngestionService.ingest", "file path -> IngestionResult"),
        ("2", "ParserFactory.get_parser", "extension -> DocumentParser"),
        ("3", "DocumentParser.parse", "file -> ParsedDocument"),
        ("4", "RecursiveTextChunker.split", "ParsedDocument -> list[DocumentChunk]"),
        ("5", "SentenceTransformerEmbedder.embed_documents", "contents -> dense vectors"),
        ("6", "BM25Embedder.embed_documents", "contents -> SparseEmbedding list"),
        ("7", "IndexingService alignment check", "chunks + dense + sparse same order"),
        ("8", "QdrantVectorStore.upsert_chunks", "three aligned lists -> points"),
        ("9", "QdrantVectorStore.remove_stale_chunks", "replace old chunks after confirmed write"),
    ]
    y = 480
    for number, title, detail in steps:
        c += box(70, y, 700, 34, f"STEP {number}: {title}", [detail], "0.95 0.97 0.99", "0.18 0.40 0.72")
        if y > 100:
            c += arrow(420, y - 4, 420, y - 26)
        y -= 48
    c += box(96, 40, 650, 42, "FINAL QDRANT POINT", ["id = UUIDv5(chunk_id) | vector['dense'] = dense embedding | vector['sparse'] = SparseVector | payload = DocumentChunk.model_dump()"], "0.98 0.96 0.90", "0.65 0.42 0.12")
    return c


def page_four() -> str:
    c = header("Query, hybrid search, and reranking sequence", "Retrieval produces candidates; reranking changes order and score, while preserving the original fusion score.")
    c += box(28, 420, 180, 82, "INPUT", ["query: str", "filters: dict | None", "candidate top-K: 20", "final top-K later"], "0.94 0.96 1.00", "0.18 0.40 0.72")
    c += box(238, 420, 180, 82, "QDRANT RETRIEVER", ["search(query, top_k, filters)", "dense_embedder.embed_query", "sparse_embedder.embed_query", "_format_results"], "0.94 0.98 0.95", "0.18 0.52 0.32")
    c += box(448, 420, 160, 82, "VECTOR STORE", ["hybrid_search", "dense prefetch: 30", "sparse prefetch: 30", "RRF output: 20"], "0.98 0.96 0.90", "0.65 0.42 0.12")
    c += box(638, 420, 176, 82, "CANDIDATES", ["list[RetrievalResult]", "fusion_score populated", "dense/sparse scores optional", "content available"], "0.98 0.94 0.94", "0.62 0.20 0.25")
    c += arrow(208, 460, 238, 460, "1") + arrow(418, 460, 448, 460, "2") + arrow(608, 460, 638, 460, "3")

    c += box(78, 258, 210, 96, "PAIR CREATION", ["CrossEncoderReranker.rerank", "for each result:", "(query, result.content)", "-> list[tuple[str, str]]"], "0.94 0.96 1.00", "0.18 0.40 0.72")
    c += box(316, 258, 210, 96, "SCORING", ["score_pairs(pairs)", "CrossEncoder.predict", "batch_size = 16", "-> list[float]"], "0.94 0.98 0.95", "0.18 0.52 0.32")
    c += box(554, 258, 210, 96, "FINAL RESULTS", ["assign rerank_score", "preserve fusion_score", "sort descending", "slice final top-K"], "0.98 0.96 0.90", "0.65 0.42 0.12")
    c += arrow(288, 306, 316, 306, "4") + arrow(526, 306, 554, 306, "5")
    c += box(130, 100, 580, 76, "RESULT SCORE SEMANTICS", ["Before reranking: score = fusion_score. After reranking: score = rerank_score.", "fusion_score is retained for comparison. Cross-encoder scores are relevance scores, not probabilities."], "0.98 0.94 0.94", "0.62 0.20 0.25")
    c += arrow(658, 420, 658, 354, "candidates")
    return c


def page_five() -> str:
    c = header("Current implementation status and next boundary", "This PDF describes the repository snapshot at generation time.")
    c += box(42, 350, 230, 150, "IMPLEMENTED NOW", ["Ingestion interfaces + parsers", "IngestionService", "TextChunker + RecursiveTextChunker", "dense embedding interfaces", "SparseEmbedding + BM25Embedder", "hybrid QdrantVectorStore", "IndexingService with two embedders", "QdrantRetriever", "IReranker + CrossEncoderReranker"], "0.94 0.98 0.95", "0.18 0.52 0.32")
    c += box(306, 350, 230, 150, "PRESENT BUT LEGACY", ["RetrievedChunk schema", "VectorRetriever interface", "GraphRetriever and graph schemas", "old dense-only tests", "old constructor expectations", "old store.search alias", "these can remain during migration"], "0.98 0.96 0.90", "0.65 0.42 0.12")
    c += box(570, 350, 230, 150, "NEXT: YOUR WORK", ["RetrievalService", "retrieve(query, top_k, filters, rerank)", "call QdrantRetriever.search", "call CrossEncoderReranker.rerank", "measure latency", "return RetrievalResponse", "then add API route and dependency"], "0.98 0.94 0.94", "0.62 0.20 0.25")
    c += arrow(272, 425, 306, 425, "migration") + arrow(536, 425, 570, 425, "next layer")
    c += txt(42, 290, "Important boundary", 12, True)
    c += txt(42, 270, "QdrantVectorStore returns raw vector-store schemas. QdrantRetriever converts them to RetrievalResult.", 9)
    c += txt(42, 252, "CrossEncoderReranker accepts RetrievalResult objects and returns copied, scored RetrievalResult objects.", 9)
    c += txt(42, 234, "RetrievalService should be the only component that decides whether reranking is enabled and what final top-K to return.", 9)
    c += txt(42, 180, "Key file links", 12, True)
    c += txt(42, 160, "backend/app/api/rag.py  |  backend/app/indexing/service.py  |  backend/app/vector_store/service.py", 8)
    c += txt(42, 144, "backend/app/retrieval/qdrant_retriever.py  |  backend/app/retrieval/schemas.py", 8)
    c += txt(42, 128, "backend/app/reranking/interfaces.py  |  backend/app/reranking/cross_encoder.py", 8)
    return c


def make_pdf() -> None:
    pages = [page_one(), page_two(), page_three(), page_four(), page_five()]
    objects: list[bytes] = []

    def add(value: str | bytes) -> int:
        objects.append(value.encode("latin-1") if isinstance(value, str) else value)
        return len(objects)

    font_regular = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_bold = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    page_ids: list[int] = []
    for content in pages:
        stream = content.encode("latin-1")
        content_id = add(f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream")
        page_id = add("")
        page_ids.append(page_id)
        objects[page_id - 1] = (
            f"<< /Type /Page /Parent 0 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
            f"/Resources << /Font << /F1 {font_regular} 0 R /F2 {font_bold} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("latin-1")

    pages_id = add("")
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{' '.join(f'{pid} 0 R' for pid in page_ids)}] /Count {len(page_ids)} >>"
    ).encode("latin-1")
    for page_id in page_ids:
        objects[page_id - 1] = objects[page_id - 1].replace(b"/Parent 0 0 R", f"/Parent {pages_id} 0 R".encode("latin-1"))
    catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")

    data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode("latin-1"))
        data.extend(obj)
        data.extend(b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    data.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    data.extend(f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1"))
    OUT.write_bytes(data)


if __name__ == "__main__":
    make_pdf()
    print(OUT)
