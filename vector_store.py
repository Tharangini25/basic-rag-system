import numpy as np
import faiss
import ollama
from sentence_transformers import SentenceTransformer

# Load embeddings
embeddings = np.load("embeddings.npy")

print("Embeddings loaded successfully!")
print("Shape:", embeddings.shape)

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings.astype("float32"))

print("Number of vectors in index:", index.ntotal)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load chunks
with open("chunks_output.txt", "r", encoding="utf-8") as file:
    chunks = file.read().split("\n\n")

# User query
query = "What is latent spatial memory?"

# Convert query to embedding
query_embedding = model.encode([query])

# Search top 3 matching chunks
distances, indices = index.search(
    query_embedding.astype("float32"),
    k=3
)

# Build context
context = ""

for idx in indices[0]:
    context += chunks[idx] + "\n\n"

# Prompt for LLM
prompt = f"""
Use the context below to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""

# Send to Ollama
response = ollama.chat(
    model="llama3.2",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print("\nAnswer:\n")
print(response["message"]["content"])