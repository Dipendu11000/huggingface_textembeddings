import os, re, numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader        
model = SentenceTransformer("BAAI/bge-small-en-v1.5")   # 384-D, 134 MB, CPU

pdf_path ="D:\\Synchrony Documents\\local_embeddings_ollama\\MARKETING-MANAGEMENT-(MM)-SYNOPSIS.pdf"
reader   = PdfReader(pdf_path)
full_text = ""
for page in reader.pages:
    full_text += page.extract_text() + " "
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

chunks = list(chunk_text(full_text, max_tokens=256))
print(f"Created {len(chunks)} chunks")
chunk_embeds = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
# shape → (N_chunks, 384)
query = "What are the core philosophies of marketing?"
query_vec = model.encode([query], convert_to_numpy=True)   # shape (1, 384)
scores = cosine_similarity(query_vec, chunk_embeds)[0]   # shape (N_chunks,)
top_k = 5
top_indices = np.argsort(scores)[-top_k:][::-1]

for rank, idx in enumerate(top_indices, 1):
    print(f"\nRank {rank}  (score={scores[idx]:.3f})")
    print(chunks[idx][:300] + "…")




print("query_vec:", query_vec)
print("chunk_embeds:", chunk_embeds)