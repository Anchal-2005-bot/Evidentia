
from src.document_loader import load_pdf
from src.text_splitter import chunk_text
from src.keyword_search import create_bm25_index, keyword_search

pages = load_pdf("data/documents/sample.pdf")

all_chunks = []

for page in pages:
    chunks = chunk_text(page["text"])
    all_chunks.extend(chunks)

bm25 = create_bm25_index(all_chunks)

query = input("Ask something about your PDF: ")

results = keyword_search(query, bm25, all_chunks)

print("\nBM25 Search Results:\n")

for i, result in enumerate(results):
    print(f"\nResult {i+1}")
    print("Score:", result["score"])
    print(result["text"])
