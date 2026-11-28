# MiniPDF AI

A lightweight PDF question-answering chatbot using Retrieval-Augmented Generation (RAG) and a Small Language Model (SLM).

## Features

- PDF text extraction
- Overlapping text chunking
- TF-IDF vectorization
- Cosine similarity-based retrieval
- Local AI inference using Ollama
- Conversation memory
- Streaming responses

## Technologies Used

- Python
- PyMuPDF
- Scikit-learn
- Ollama
- Qwen2.5 1.5B

## Installation

1. Install Python and Ollama.
2. Install Python dependencies:

   `pip install -r requirements.txt`

3. Download the AI model:

   `ollama pull qwen2.5:1.5b`

4. Place your own PDF in the project directory as `resume.pdf`, or update the filename in `main.py`.

5. Run the application:

   `python main.py`

## Limitations

- Supports text-based PDFs.
- Uses keyword-based retrieval.
- May generate incomplete or inaccurate responses.

## Purpose

This project was developed as a practical learning experiment to understand the fundamental concepts of RAG and local language model integration.