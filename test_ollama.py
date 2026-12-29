import ollama

response = ollama.chat(
    model="qwen2.5-coder:3b",
    messages=[
        {
            "role": "user",
            "content": "Explain what a write-ahead log is in a database."
        }
    ]
)

print(response["message"]["content"])