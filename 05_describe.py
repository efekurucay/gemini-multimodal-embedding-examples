"""
Gemini Embedding 2 - Video Ne Hakkında?
Kaydedilmiş bir video embedding'ini önceden tanımlanmış konularla karşılaştırır
ve videonun hangi konularla ilgili olduğunu bulur.

Kullanım:
  python 05_describe.py embeddings/sample_video_20260311_131011.json
  python 05_describe.py embeddings/sample_video_20260311_131011.json --top 10
"""

import os
import sys
import json
import argparse
from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

# ── Konu havuzu (max 100, API limiti) ──────────────────────────────────────
TOPICS = [
    # ── Yemek & İçecek ─────────────────────────────────────────────────────
    "yemek yeme, restoranda yemek",
    "sokak yemeği yeme, street food",
    "tatlı yeme, dessert eating",
    "fast food yeme, hamburger, pizza, döner",
    "kahvaltı yapma, breakfast",
    "ızgara et, barbecue, mangal",
    "dondurma yeme, ice cream",
    "künefe yeme, baklava, Türk tatlısı",
    "sushi, Japon yemeği yeme",
    "kahve içme, cafe ortamı, espresso",
    "çay içme, çay servisi",
    "alkollü içecek, bira, şarap, kokteyl",
    "yemek pişirme, mutfakta yemek yapma",

    # ── Spor & Fitness ──────────────────────────────────────────────────────
    "futbol maçı oynama, soccer",
    "basketbol oynama",
    "yüzme, havuz, denizde yüzme",
    "koşma, maraton, jogging",
    "bisiklet sürme, cycling",
    "yoga yapma, meditasyon",
    "spor salonu, gym, ağırlık kaldırma",
    "dans etme, dans gösterisi",
    "kayak yapma, snowboard",
    "sörf yapma, dalga",
    "boks, dövüş sporları, martial arts",
    "motosiklet sürme",

    # ── Doğa & Manzara ──────────────────────────────────────────────────────
    "orman, ağaçlar, doğa yürüyüşü",
    "dağ manzarası, tırmanma, hiking",
    "deniz kenarı, plaj, sunset",
    "nehir, şelale, göl",
    "çöl manzarası, kum tepeleri",
    "kar yağışı, kış manzarası",
    "gün batımı, gün doğumu manzarası",
    "çiçekler, bahçe, botanik",
    "yağmur, fırtına, hava olayları",

    # ── Şehir & İç Mekan ────────────────────────────────────────────────────
    "büyük şehir, metropol, gökdelen",
    "sokak, çarşı, pazar yeri",
    "alışveriş merkezi, AVM, mağaza",
    "ev içi, oturma odası, yaşam alanı",
    "restoran, kafe, bar ortamı",
    "otel, tatil köyü, resort",
    "havalimanı, tren istasyonu",
    "müze, galeri, sergi",
    "okul, üniversite, sınıf ortamı",
    "ofis ortamı, iş yeri, toplantı",
    "araç içi, araba kullanma",

    # ── Hayvanlar ───────────────────────────────────────────────────────────
    "köpek, sevimli köpek, puppy",
    "kedi, yavru kedi, kitten",
    "kuş, papağan uçuşu",
    "balık, akvaryum, dalış",
    "at, ahır, çiftlik",
    "vahşi hayvanlar, aslan, kaplan, safari",
    "fil, zürafa, zebra, Afrika hayvanları",
    "yunus, balina, deniz canlıları",

    # ── İnsan & Sosyal Hayat ────────────────────────────────────────────────
    "aile bir arada, ebeveyn ve çocuk",
    "bebek, yeni doğan, çocuk oynaması",
    "arkadaş grubu, sosyal buluşma",
    "romantik çift, sevgililer, aşk",
    "düğün, nikah töreni, gelin damat",
    "doğum günü partisi, kutlama",
    "mezuniyet töreni, diploma",
    "dini tören, ibadet, cami, kilise",
    "protesto, gösteri, kalabalık",

    # ── Sanat & Yaratıcılık ─────────────────────────────────────────────────
    "resim yapma, boyama, sanat atölyesi",
    "fotoğrafçılık, kamera çekimi",
    "film çekimi, video prodüksiyon",
    "müzik aleti çalma, gitar, piyano",
    "şarkı söyleme, konser performansı",
    "DJ, elektronik müzik, kulüp",
    "klasik müzik, orkestra",
    "sokak sanatı, graffiti, mural",
    "moda, kıyafet tasarımı, defile",

    # ── Teknoloji & Araçlar ─────────────────────────────────────────────────
    "bilgisayar kullanma, kodlama, yazılım",
    "akıllı telefon kullanma, sosyal medya",
    "oyun oynama, gaming, esports",
    "robot, yapay zeka, teknoloji",
    "araba, lüks araç",
    "uçak, havacılık, kokpit",
    "drone, insansız hava aracı",
    "fabrika, üretim, endüstri",

    # ── Seyahat & Turizm ────────────────────────────────────────────────────
    "İstanbul manzarası, Boğaz, Türkiye",
    "Paris, Eyfel Kulesi, Fransa",
    "Tokyo, Japonya, Asya şehri",
    "Maldivler, tropik ada, tatil",
    "Kapadokya, balon turu",
    "safari turu, Afrika",

    # ── Duygusal Ton & Atmosfer ─────────────────────────────────────────────
    "mutluluk, neşe, gülme, kahkaha",
    "ağlama, üzüntü, duygusal sahne",
    "korku, gerilim, karanlık sahne",
    "heyecan, aksiyon, yoğun tempo",
    "sakinlik, huzur, meditasyon",
    "şaşırma, sürpriz, inanılmaz an",
    "gurur, zafer, başarı kutlaması",
    "nostalji, anılar, eski zamanlar",
    "komedi, eğlence, şaka",
    "romantizm, yumuşak ışık, sevgi",
]

assert len(TOPICS) <= 100, f"TOPICS listesi {len(TOPICS)} — API limiti 100!"


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def score_bar(score: float, width: int = 25) -> str:
    clamped = max(0.0, min(1.0, score))
    filled = int(clamped * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}]"


def describe(embedding_path: str, top_k: int = 8):
    # ── Kaydedilmiş embedding'i yükle ─────────────────────────────────────
    if not os.path.exists(embedding_path):
        print(f"❌ Dosya bulunamadı: {embedding_path}")
        sys.exit(1)

    with open(embedding_path) as f:
        data = json.load(f)

    video_vec = data["values"]
    source = data.get("source", embedding_path)
    print(f"\n📹 Video: {os.path.basename(source)}")
    print(f"   Embedding boyutu: {data.get('dimensions', len(video_vec))}")
    print(f"   {len(TOPICS)} konu karşılaştırılıyor...\n")

    # ── Konuları toplu embed et ────────────────────────────────────────────
    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=TOPICS,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )

    # ── Skorla ────────────────────────────────────────────────────────────
    scored = []
    for topic, emb in zip(TOPICS, result.embeddings):
        sim = cosine_similarity(video_vec, emb.values)
        scored.append((sim, topic))

    scored.sort(reverse=True)

    # ── Sonuçları göster ──────────────────────────────────────────────────
    print("=" * 65)
    print(f"  Bu video en çok şunlarla ilgili (Top {top_k}):")
    print("=" * 65)

    for i, (sim, topic) in enumerate(scored[:top_k], 1):
        bar = score_bar(sim)
        tag = topic.split(",")[0].strip()
        print(f"  #{i:<2} {sim*100:>5.1f}%  {bar}  {tag}")

    print("=" * 65)

    # ── En güçlü etiketleri özetle ────────────────────────────────────────
    threshold = 0.45
    strong = [(sim, t.split(",")[0].strip()) for sim, t in scored if sim >= threshold]

    print(f"\n🏷️  Güçlü etiketler (>{threshold*100:.0f}%):")
    if strong:
        for sim, tag in strong:
            print(f"   • {tag}  ({sim*100:.1f}%)")
    else:
        best_sim, best_topic = scored[0]
        print(f"   En yakın: {best_topic.split(',')[0].strip()} ({best_sim*100:.1f}%)")
        print(f"   (Hiçbir konu %{threshold*100:.0f} eşiğini aşmadı — özel konu olabilir)")


# ── CLI ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video embedding'ini analiz et")
    parser.add_argument("embedding", help="JSON embedding dosyası yolu")
    parser.add_argument("--top", type=int, default=8, help="Kaç konu gösterilsin (varsayılan: 8)")
    args = parser.parse_args()

    describe(args.embedding, top_k=args.top)
