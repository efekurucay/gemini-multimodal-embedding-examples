"""
Gemini Embedding 2 - Video Embed Örneği
gemini-embedding-2-preview ile video embedding nasıl yapılır.

Desteklenen formatlar: MP4, MOV
Desteklenen codec: H264, H265, AV1, VP9
Maksimum süre: 128 saniye
"""

import os
import sys
import json
from datetime import datetime
from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

# ── Yöntem 1: Inline (küçük videolar için) ──────────────────────────────────
def embed_video_inline(video_path: str) -> list[float]:
    """Videoyu byte olarak okur ve embed eder (küçük dosyalar için uygundur)."""
    with open(video_path, "rb") as f:
        video_bytes = f.read()

    mime_type = "video/mp4"
    if video_path.endswith(".mov"):
        mime_type = "video/quicktime"

    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=[
            types.Part.from_bytes(
                data=video_bytes,
                mime_type=mime_type,
            )
        ],
    )
    return result.embeddings[0].values


# ── Yöntem 2: Files API (büyük videolar için önerilen) ──────────────────────
def embed_video_via_files_api(video_path: str) -> list[float]:
    """
    Videoyu Files API aracılığıyla yükler ve embed eder.
    Büyük dosyalar (>10MB) için bu yöntemi kullanın.
    """
    print(f"  Video yükleniyor: {video_path}")
    video_file = client.files.upload(
        file=video_path,
        config=types.UploadFileConfig(
            display_name=os.path.basename(video_path),
        ),
    )
    print(f"  Yüklendi: {video_file.name} ({video_file.state})")

    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=[
            types.Part.from_uri(
                file_uri=video_file.uri,
                mime_type=video_file.mime_type,
            )
        ],
    )

    # Temizle
    client.files.delete(name=video_file.name)
    print(f"  Dosya silindi: {video_file.name}")

    return result.embeddings[0].values


# ── Yöntem 3: Video + Metin (çapraz modal) ─────────────────────────────────
def embed_video_with_text(video_path: str, description: str) -> list[float]:
    """
    Video ve metin açıklamasını birleşik tek bir embedding'e dönüştürür.
    Birden fazla Part tek Content içinde → 1 embedding üretir.
    """
    with open(video_path, "rb") as f:
        video_bytes = f.read()

    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=[
            types.Content(
                parts=[
                    types.Part(text=description),
                    types.Part.from_bytes(
                        data=video_bytes,
                        mime_type="video/mp4",
                    ),
                ]
            )
        ],
    )
    return result.embeddings[0].values


# ── Uzun video: segment'lere bölerek embed ─────────────────────────────────
def embed_long_video_in_chunks(
    segment_paths: list[str], overlap_description: str = ""
) -> list[float]:
    """
    128 saniyeyi aşan videolar için segmentlere böl ve ortalamasını al.
    segment_paths: her biri ≤128s olan MP4 dosya yolları listesi
    """
    all_embeddings = []
    for path in segment_paths:
        print(f"  Segment embed ediliyor: {path}")
        emb = embed_video_inline(path)
        all_embeddings.append(emb)

    # Basit ortalama (daha iyi sonuç için ağırlıklı ortalama kullanılabilir)
    mean_vec = np.mean(all_embeddings, axis=0)
    normalized = mean_vec / np.linalg.norm(mean_vec)
    return normalized.tolist()


# ── Embedding'i diske kaydet ───────────────────────────────────────────────
def save_embedding(embedding: list[float], source_path: str, label: str = "") -> str:
    """
    Embedding'i JSON dosyasına kaydeder.
    Döner: kaydedilen dosya yolu
    """
    os.makedirs("embeddings", exist_ok=True)
    basename = os.path.splitext(os.path.basename(source_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"embeddings/{basename}_{label}_{timestamp}.json" if label else f"embeddings/{basename}_{timestamp}.json"

    data = {
        "source": source_path,
        "label": label,
        "model": "gemini-embedding-2-preview",
        "created_at": datetime.now().isoformat(),
        "dimensions": len(embedding),
        "values": embedding,
    }
    with open(out_path, "w") as f:
        json.dump(data, f)

    print(f"  💾 Kaydedildi: {out_path}")
    return out_path


# ── Örnek: Metin sorgusu vs Video benzerliği ───────────────────────────────
def search_video_by_text(video_paths: list[str], query: str) -> None:
    """Metin sorgusuna göre videolar arasında semantik arama yapar."""

    def cosine_sim(a, b):
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    # Sorgu embedding'i
    query_result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    query_vec = query_result.embeddings[0].values

    # Video embedding'leri
    scores = []
    for path in video_paths:
        print(f"  Video embed: {path}")
        video_vec = embed_video_inline(path)
        sim = cosine_sim(query_vec, video_vec)
        scores.append((sim, path))

    scores.sort(reverse=True)
    print(f"\nSorgu: '{query}'")
    print("Sonuçlar (benzerlik skoru):")
    for sim, path in scores:
        print(f"  [{sim:.4f}] {os.path.basename(path)}")


# ── Ana akış ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanım: python 02_video_embedding.py <video.mp4>")
        print("\nÖzel bir video dosyası belirtilmedi.")
        print("Lütfen bir .mp4 veya .mov dosyası sağlayın (max 128 saniye).")
        print("\nTest için küçük bir video indirebilirsiniz:")
        print("  curl -L 'https://www.w3schools.com/html/mov_bbb.mp4' -o sample.mp4")
        sys.exit(1)

    video_file = sys.argv[1]

    if not os.path.exists(video_file):
        print(f"Dosya bulunamadı: {video_file}")
        sys.exit(1)

    file_size_mb = os.path.getsize(video_file) / (1024 * 1024)
    print(f"\n📹 Video: {video_file} ({file_size_mb:.2f} MB)")

    print("\n[1] Inline embed yapılıyor...")
    embedding = embed_video_inline(video_file)
    print(f"  Embedding boyutu: {len(embedding)}")
    print(f"  İlk 5 değer: {embedding[:5]}")
    saved = save_embedding(embedding, video_file, label="video")

    print("\n[2] Video + Metin (çapraz modal) embed yapılıyor...")
    multimodal_emb = embed_video_with_text(video_file, "Bu bir örnek video açıklamasıdır")
    print(f"  Multimodal embedding boyutu: {len(multimodal_emb)}")
    save_embedding(multimodal_emb, video_file, label="video_text")

    print(f"\n✅ Video embedding tamamlandı!")
    print(f"   Embeddingler 'embeddings/' klasörüne kaydedildi.")
    print(f"   Yükleyip kullanmak için:")
    print(f"     import json")
    print(f"     data = json.load(open('{saved}'))")
    print(f"     vec = data['values']  # {len(embedding)} boyutlu liste")
