"""
Gemini Embedding 2 - Metin Embed Örneği
gemini-embedding-2-preview ile text embedding nasıl yapılır.
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

# ── 1. Tek metin embed ──────────────────────────────────────────────────────
result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents="What is the meaning of life?",
)
embedding = result.embeddings[0]
print(f"Embedding boyutu (default 3072): {len(embedding.values)}")

# ── 2. Birden fazla metin aynı anda ────────────────────────────────────────
texts = [
    "Türkiye'nin başkenti nedir?",
    "Ankara Türkiye'nin başkentidir.",
    "Python programlama dili nasıl öğrenilir?",
]

result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=texts,
)

print(f"\n{len(result.embeddings)} adet embedding üretildi.")

# ── 3. Task type ile RETRIEVAL kullanımı ────────────────────────────────────
query_result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents="Türkiye başkenti",
    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
)

doc_result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=texts,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
)

# Cosine similarity hesapla
def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

query_vec = query_result.embeddings[0].values
print("\nSorgu ile döküman benzerlikleri:")
for text, doc_emb in zip(texts, doc_result.embeddings):
    sim = cosine_similarity(query_vec, doc_emb.values)
    print(f"  [{sim:.4f}] {text}")

# ── 4. Küçük boyutlu embedding (768D) ──────────────────────────────────────
result_768 = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents="Küçük boyutlu embedding örneği",
    config=types.EmbedContentConfig(output_dimensionality=768),
)

emb_arr = np.array(result_768.embeddings[0].values)
normalized = emb_arr / np.linalg.norm(emb_arr)  # normalize et!
print(f"\n768D embedding norm: {np.linalg.norm(normalized):.6f} (1'e yakın olmalı)")
print("✅ Metin embedding tamamlandı.")
