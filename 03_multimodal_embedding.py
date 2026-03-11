"""
Gemini Embedding 2 - Çok Modlu (Multimodal) Embed Örneği
Metin + Görüntü + Video birleşik embedding ve çapraz modal arama.
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ── Metin → Metin benzerliği ────────────────────────────────────────────────
print("=" * 60)
print("1. Metin ↔ Metin Benzerliği")
print("=" * 60)

queries = ["köpek", "araba", "seyahat"]
documents = [
    "The puppy is playing in the garden.",
    "The car is parked in the garage.",
    "I love traveling to new countries.",
]

q_result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=queries,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
)
d_result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=documents,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
)

for q, q_emb in zip(queries, q_result.embeddings):
    best_score, best_doc = max(
        [(cosine_sim(q_emb.values, d_emb.values), doc)
         for doc, d_emb in zip(documents, d_result.embeddings)],
    )
    print(f"  Sorgu: '{q}' → En iyi eşleşme ({best_score:.3f}): {best_doc}")


# ── Görüntü + Metin → Tek embedding ────────────────────────────────────────
def embed_image_with_text(image_path: str, caption: str) -> list[float]:
    """Görüntü ve başlığını birleşik olarak embed eder."""
    with open(image_path, "rb") as f:
        img_bytes = f.read()

    mime = "image/jpeg"
    if image_path.lower().endswith(".png"):
        mime = "image/png"

    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=[
            types.Content(
                parts=[
                    types.Part(text=caption),
                    types.Part.from_bytes(data=img_bytes, mime_type=mime),
                ]
            )
        ],
    )
    return result.embeddings[0].values


# ── Video + Metin → Tek embedding ──────────────────────────────────────────
def embed_video_with_caption(video_path: str, caption: str) -> list[float]:
    """Video ve açıklamasını birleşik olarak embed eder."""
    with open(video_path, "rb") as f:
        vid_bytes = f.read()

    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=[
            types.Content(
                parts=[
                    types.Part(text=caption),
                    types.Part.from_bytes(data=vid_bytes, mime_type="video/mp4"),
                ]
            )
        ],
    )
    return result.embeddings[0].values


# ── Metin → Video çapraz modal arama ───────────────────────────────────────
def cross_modal_search(video_items: list[dict], query: str):
    """
    video_items: [{"path": "...", "caption": "..."}]
    Metin sorgusuna göre videoları sıralar.
    """
    print(f"\n{'=' * 60}")
    print(f"2. Çapraz Modal Arama: Metin → Video")
    print(f"{'=' * 60}")

    # Sorgu embedding
    q_result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    q_vec = q_result.embeddings[0].values

    # Video embedding'leri hesapla ve karşılaştır
    scores = []
    for item in video_items:
        if not os.path.exists(item["path"]):
            print(f"  ⚠️  Dosya yok, atlanıyor: {item['path']}")
            continue
        print(f"  Embed: {item['path']}")
        v_vec = embed_video_with_caption(item["path"], item["caption"])
        sim = cosine_sim(q_vec, v_vec)
        scores.append((sim, item["path"], item["caption"]))

    if not scores:
        print("  Embed edilecek video bulunamadı.")
        return

    scores.sort(reverse=True)
    print(f"\n  Sorgu: '{query}'")
    for sim, path, caption in scores:
        print(f"  [{sim:.4f}] {os.path.basename(path)} – {caption}")


# ── Örnek çalıştırma ────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Görüntü veya video dosyaları varsa test et
    sample_videos = [
        {"path": "sample.mp4", "caption": "A dog playing in the park"},
        {"path": "sample2.mp4", "caption": "A car driving on the highway"},
    ]

    cross_modal_search(sample_videos, "puppy running")

    print("\n✅ Multimodal embedding demo tamamlandı!")
    print("   Gerçek dosyalar için video/görüntü yollarını güncelleyin.")
