from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np

# Load PDF document
pdf_path = "data/paper1.pdf"
reader = PdfReader(pdf_path)

# Extract text from all pages
text = ""

for page in reader.pages:
    text += page.extract_text()

# Display first 1000 characters to verify extraction
print(text[:1000])


# ---------------------------
# DOCUMENT PREPROCESSING
# ---------------------------

# Clean text by removing extra spaces and line breaks
cleaned_text = " ".join(text.split())


# ---------------------------
# DOCUMENT CHUNKING
# ---------------------------

# Define chunk size and overlap
chunk_size = 1000
chunk_overlap = 200

chunks = []
start = 0

# Split document into overlapping chunks
while start < len(cleaned_text):
    end = start + chunk_size
    chunk = cleaned_text[start:end]
    chunks.append(chunk)

    # Move forward while keeping overlap between chunks
    start += chunk_size - chunk_overlap


# ---------------------------
# VERIFY CHUNKING
# ---------------------------

print("Total chunks:", len(chunks))
print("First chunk:")
print(chunks[0])


# ---------------------------
# SAVE CHUNKS
# ---------------------------

# Save chunks to a text file for inspection
with open("chunks_output.txt", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(chunk + "\n\n")


# ---------------------------
# EMBEDDING GENERATION
# ---------------------------

# Load sentence transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert text chunks into vector embeddings
embeddings = model.encode(chunks)

# Verify embedding output
print("Number of chunks:", len(chunks))
print("Number of embeddings:", len(embeddings))
print("Embedding dimension:", len(embeddings[0]))


# ---------------------------
# SAVE EMBEDDINGS
# ---------------------------

# Save embeddings for later use in FAISS
np.save("embeddings.npy", embeddings)

print("Embeddings saved successfully!")