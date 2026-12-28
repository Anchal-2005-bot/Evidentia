
from src.document_loader import load_pdf
from src.text_splitter import chunk_text
from src.embeddings import generate_embeddings
from src.vector_store import create_vector_store
from src.retriever import search_documents
from src.keyword_search import create_bm25_index, keyword_search
from src.hybrid_search import hybrid_search


# 1. Load PDF
pages = load_pdf("data/documents/sample.pdf")

# 2. Extract text from every page
text = "\n".join(page["text"] for page in pages)

# 3. Split text into chunks
chunks = chunk_text(text)

print("Total chunks:", len(chunks))
print("First chunk type:", type(chunks[0]))


# 4. Generate embeddings
model, embeddings = generate_embeddings(chunks)

# 5. Create FAISS vector index
index = create_vector_store(embeddings)

# 6. Create BM25 keyword index
bm25 = create_bm25_index(chunks)


# 7. Ask a question
query = input("\nAsk something about your PDF: ")


# 8. Semantic search using FAISS
semantic_results = search_documents(
    query,
    model,
    index,
    chunks,
    top_k=10
)


# 9. Keyword search using BM25
keyword_results = keyword_search(
    query,
    bm25,
    chunks,
    top_k=10
)


# 10. Combine both rankings using RRF
final_results = hybrid_search(
    semantic_results,
    keyword_results,
    top_k=5
)


# 11. Display hybrid search results
print("\n========== HYBRID SEARCH RESULTS ==========\n")

for rank, result in enumerate(final_results, start=1):

    print(f"Rank: {rank}")
    print(f"Chunk Index: {result['index']}")
    print(f"RRF Score: {result['rrf_score']:.6f}")
    print("Text:")
    print(result["text"][:500])
    print("-" * 60)


print("\nHybrid search completed!")
