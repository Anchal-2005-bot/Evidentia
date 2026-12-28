
from src.document_loader import load_pdf
from src.text_splitter import chunk_pages
from src.embeddings import generate_embeddings
from src.vector_store import create_vector_store
from src.keyword_search import create_bm25_index, keyword_search
from src.retriever import search_documents
from src.hybrid_search import hybrid_search
from src.generator import generate_answer
import re
import sys

# Step 1: Load PDF
pages = load_pdf("data/documents/sample.pdf")


# Step 2: Extract and split text
# Split PDF pages while preserving page numbers
chunk_data = chunk_pages(pages)

# Extract only text for embeddings and retrieval
all_chunks = [chunk["text"] for chunk in chunk_data]

print("Total chunks:", len(all_chunks))

print("Total chunks:", len(all_chunks))


# Step 3: Generate embeddings
model, embeddings = generate_embeddings(all_chunks)


# Step 4: Create FAISS index
index = create_vector_store(embeddings)


# Step 5: Create BM25 index
bm25 = create_bm25_index(all_chunks)


# Step 6: Ask question
query = input("\nAsk something about your PDF: ")


# Step 7: Semantic search
semantic_results = search_documents(
    query,
    model,
    index,
    all_chunks,
    top_k=10
)


# Step 8: Keyword search
keyword_results = keyword_search(
    query,
    bm25,
    all_chunks,
    top_k=10
)
best_distance = semantic_results[0]["distance"]
best_bm25_score = keyword_results[0]["score"]

if best_distance > 1.2 and best_bm25_score <= 0:

    print("\n========== TRUSTRAG ANSWER ==========\n")
    print("I could not find this information in the document.")
    print("\nNo reliable retrieval evidence found.")

    sys.exit()

print("\n========== SEMANTIC SCORES ==========")

for result in semantic_results[:5]:
    print(
        "Chunk:", result["index"],
        "| Distance:", round(result["distance"], 4)
    )

print("\n========== BM25 SCORES ==========")

for result in keyword_results[:5]:
    print(
        "Chunk:", result["index"],
        "| Score:", round(result["score"], 4)
    )


# Step 9: Hybrid search
final_results = hybrid_search(
    semantic_results,
    keyword_results,
    top_k=5
)


# Step 10: Display retrieved chunks
print("\n--- HYBRID RETRIEVED CHUNKS ---")


for rank, result in enumerate(final_results, start=1):

    chunk_index = result["index"]
    page_number = chunk_data[chunk_index]["page"]

    print(f"\nChunk {rank}")
    print("Chunk Index:", chunk_index)
    print("Page Number:", page_number)
    print("RRF Score:", result["rrf_score"])
    print(result["text"][:500])


# Step 11: Generate answer using Qwen3
answer = generate_answer(query, final_results, chunk_data)

print("\n========== TRUSTRAG ANSWER ==========\n")
print(answer)




print("\n========== SOURCES ==========\n")

# Find the source chunk IDs returned by the LLM
match = re.search(
    r"Source chunk IDs:\s*(.*)",
    answer,
    re.IGNORECASE
)

source_pages = set()

if match:
    source_text = match.group(1)

    if "none" not in source_text.lower():

        # Extract numeric chunk IDs
        predicted_ids = re.findall(r"\d+", source_text)

        # Only accept IDs that were actually retrieved
        retrieved_ids = {
            result["index"] for result in final_results
        }

        for chunk_id in predicted_ids:
            chunk_id = int(chunk_id)

            if chunk_id in retrieved_ids:
                page_number = chunk_data[chunk_id]["page"]
                source_pages.add(page_number)

# Display validated page numbers
if source_pages:
    for page_number in sorted(source_pages):
        print(f"Document: sample.pdf | Page: {page_number}")
else:
    print("No verified sources found.")
