import ollama

response = ollama.chat(
    model="llama3.2",
    messages=[
        {
            "role": "user",
            "content": "What is machine learning in one sentence?"
        }
    ]
)

print(response["message"]["content"])