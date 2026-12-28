
import ollama

response = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": "Explain RAG in two simple sentences."
        }
    ]
)

print(response["message"]["content"])

