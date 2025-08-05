import requests
import numpy as np
from PyPDF2 import PdfReader
from sklearn.metrics.pairwise import cosine_similarity

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + " "
    return text

def chunk_text(text, max_tokens=256):
    words = text.split()
    chunk = []
    current_len = 0
    for w in words:
        current_len += 1
        chunk.append(w)
        if current_len >= max_tokens:
            yield " ".join(chunk)
            chunk.clear()
            current_len = 0
    if chunk:
        yield " ".join(chunk)
query = "What are the core philosophies of marketing?"
pdf_path = "D:\\Synchrony Documents\\local_embeddings_ollama\\MARKETING-MANAGEMENT-(MM)-SYNOPSIS.pdf"
full_text = extract_text_from_pdf(pdf_path)

chunks = list(chunk_text(full_text, max_tokens=256))
resp = requests.post("http://localhost:11434/api/embeddings",
                     json={"model": "znbang/bge:small-en-v1.5-f32", "prompt": query})
query_vec = np.array(resp.json()["embedding"], dtype=np.float32)
chunk_vecs = []
for c in chunks:
    r = requests.post("http://localhost:11434/api/embeddings",
                      json={"model": "znbang/bge:small-en-v1.5-f32", "prompt": c})
    chunk_vecs.append(np.array(r.json()["embedding"], dtype=np.float32))
chunk_vecs = np.vstack(chunk_vecs)  # (N_chunks, 384)
scores = cosine_similarity([query_vec], chunk_vecs)[0]
top_idx = np.argmax(scores)
print("Most relevant chunk:")
print(chunks[top_idx])

print("query_vec",query_vec)
print("query_vec shape",len(query_vec))
print("chunk_vecs",chunk_vecs)
print("chunk_vecs shape",len(chunk_vecs))
