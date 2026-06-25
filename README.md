# Basic RAG System

A Retrieval-Augmented Generation (RAG) system built in Python for document-based question answering.

## Features

* Extracts text from PDF documents
* Splits documents into manageable chunks
* Generates embeddings using Sentence Transformers
* Stores embeddings in a FAISS vector database
* Retrieves relevant chunks through semantic search
* Generates answers using an LLM

## Technologies Used

* Python
* PyPDF
* Sentence Transformers
* FAISS
* NumPy
* Ollama

## Workflow

PDF → Text Extraction → Chunking → Embedding Generation → FAISS Indexing → Semantic Retrieval → LLM Response
