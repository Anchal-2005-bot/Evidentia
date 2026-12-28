
from src.document_loader import load_pdf
from src.text_splitter import chunk_text
from src.embeddings import generate_embeddings, model
from src.vector_store import create_vector_store
from src.retriever import search_documents

pages = load_pdf("data/documents/sample.pdf")

all_chunks = []

for page in pages:
    chunks = chunk_text(page["text"])
    all_chunks.extend(chunks)

model,embeddings = generate_embeddings(all_chunks)

index = create_vector_store(embeddings)

query = input("Ask something about your PDF: ")

results = search_documents(query, model, index, all_chunks)

print("\nRelevant information found:\n")

for i, result in enumerate(results):
    print(f"\nResult {i+1}:")
    print("Distance:", result["distance"])
    print(result["text"])
