"""
Gemini Embedding 2 - Sorgu Arama
Verilen metin sorgusunu embeddings/ klasöründeki kayıtlı embedding'lerle karşılaştırır.

Kullanım:
  python 04_search.py "köpek parkta koşuyor"
  python 04_search.py "beach sunset" --top 3
"""

import os
import sys
import json
import glob
import argparse
from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_embeddings(folder: str = "embeddings") -> list[dict]:
    """embeddings/ klasöründeki tüm JSON dosyalarını yükler."""
    files = glob.glob(os.path.join(folder, "*.json"))
    if not files:
        print(f"❌ '{folder}/' klasöründe hiç embedding bulunamadı.")
        print("   Önce 02_video_embedding.py ile bir video embed et.")
        sys.exit(1)

    records = []
    for f in files:
        with open(f) as fp:
            data = json.load(fp)
            data["_file"] = f
            records.append(data)
    return records


def score_bar(score: float, width: int = 30) -> str:
    """0-1 arası cosine skoru görsel bar olarak gösterir."""
    # cosine -1..1 → bar için 0..1 aralığına clamp et
    clamped = max(0.0, min(1.0, score))
    filled = int(clamped * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}]"


def search(query: str, top_k: int = 5):
    records = load_embeddings()

    print(f"\n🔍 Sorgu: \"{query}\"")
    print(f"   {len(records)} adet embedding karşılaştırılıyor...\n")

    # Sorgu embedding'i al
    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    query_vec = result.embeddings[0].values

    # Her kayıtlı embedding ile karşılaştır
    scored = []
    for rec in records:
        sim = cosine_similarity(query_vec, rec["values"])
        # Ham cosine'i direkt yüzde olarak göster (0.55 cosine → %55)
        # (sim+1)/2 yapay olarak şişirir, KULLANMA
        pct = sim * 100
        scored.append({
            "score": sim,
            "pct": pct,
            "source": rec.get("source", "?"),
            "label": rec.get("label", ""),
            "file": rec["_file"],
            "dims": rec.get("dimensions", len(rec["values"])),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    # ── Sonuçları göster ────────────────────────────────────────────────────
    print("=" * 60)
    print(f"{'Sıra':<5} {'Benzerlik':>10}  {'Görsel':32}  Dosya")
    print("=" * 60)

    for i, item in enumerate(scored[:top_k], 1):
        bar = score_bar(item["score"])
        label = f"[{item['label']}]" if item["label"] else ""
        fname = os.path.basename(item["source"])
        print(f"#{i:<4} {item['pct']:>8.1f}%  {bar}  {fname} {label}")

    print("=" * 60)

    best = scored[0]
    print(f"\n✅ En yakın eşleşme: {os.path.basename(best['source'])}")
    print(f"   Benzerlik skoru: %{best['pct']:.1f}  ({best['score']:.4f} cosine)")

    # Cosine eşik değerleri (ham): 
    # >0.6 → çok yüksek, 0.4-0.6 → orta, <0.4 → düşük/ilgisiz
    if best["score"] >= 0.60:
        print("   → Yüksek benzerlik 🟢")
    elif best["score"] >= 0.40:
        print("   → Orta benzerlik 🟡")
    else:
        print("   → Düşük / ilgisiz 🔴")


# ── CLI ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embedding arama")
    parser.add_argument("query", help="Arama sorgusu (metin)")
    parser.add_argument("--top", type=int, default=5, help="Kaç sonuç gösterilsin (varsayılan: 5)")
    parser.add_argument("--folder", default="embeddings", help="Embedding klasörü")
    args = parser.parse_args()

    search(args.query, top_k=args.top)
