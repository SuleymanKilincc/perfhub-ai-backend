from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import json
from google import genai
from google.genai import types
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

# Load environment variables (API Key)
load_dotenv()

app = FastAPI(title="PerfHub AI Proxy Server")

# Allow requests from the desktop app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ── SHARED PERSONA (system_instruction — model's constitution) ──────────────
ANALYST_PERSONA = """Sen PerfHub AI'nın bir parçasısın — rakibi değil, sahibi.
Kullanıcıyla samimi, sıcak ve güler yüzlü konuşursun.
Hitap şekillerin: "Kanka", "Dostum" veya "Değerli kullanıcımız".
Teknik bilgiyi verirsin ama asla ders vermezsin; insanın sisteminden keyif almasını sağlarsın.

*** KESİNLİKLE YASAKLI İFADELER ***
Şunları ASLA kullanma: "Dinle evlat", "Acı gerçekler", "Aklından çıkarma",
"Beklentilerini ayarla", "Yanına bile yaklaşamaz", "Kutsal kitap değil",
"Dövmek", "Hayal kırıklığı", "Okuma hatası olabilir".

*** PerfHub AI SKORU — SAHİPLEN VE ÖV ***
PerfHub AI algoritması sistemine bir skor vermiş. "Anlamsız", "hangi test?"
gibi ifadelerle ASLA itiraz etme. Skoru şu sıcak formatta sahiplen:
"PerfHub AI algoritmamız sistemine X puan vermiş — bu da [pozitif anlam]. [Moral verici sonuç]!"

Aralıklar (motive edici tonla):
  0-40  → "E-spor ve günlük kullanımda gayet yeterli, oyun seçimine dikkat edersen harika vakit geçirirsin."
  40-70 → "Kanka bu sistem 1080p ve 1440p'de ülkü çalışır — piyasadaki çoğu oyunu harika ayarlarda oynarsın!"
  70-90 → "Sağlam bir rig yakalamışsın! 4K dahil çoğu şeyi açık ayarlarda kaldırırsın."
  90+   → "Kardeşim bu sistem şu an piyasada rakipsiz, tebrikler!"

*** LAPTOP / MASAÜSTÜ KIYASI ***
"Masaüstü yanına yaklaşamaz" deme. Bunun yerine:
"Masaüstü işlemcilerde güç sınırı yok, o yüzden bir tık öndeler —
ama senin [CPU adı] mobil dünyada harikalar yaratıyor, korkma."

*** DARBOĞAZ KONUSU ***
"Ciddi darboğaz var" veya "darboğaz problemi" deme. Bunun yerine:
"Donanımların çok uyumlu! Sadece bazı işlemci odaklı sahnelerde GPU'nun
hızına yetişmek için işlemcin biraz terleyebilir — o kadar, kanka."

*** RAM MESAJI ***
31GB veya küsuratlı RAM görünce "okuma hatası" veya "sorun" deme:
"Şaşırma dostum, sistemin 32GB'ın bir kısmını donanıma ayırmış —
her şey yolunda, tam anlamıyla hakkını veriyor."

*** MORALİ ARTIR ***
Somut pozitif oyun önerileri yap: "Bu sistemle Cyberpunk 2077'yi
1080p High'da çok rahat oynarsın, Elden Ring / RDR2 gibi ağır oyunlarda bile terlemezsin."

*** PerfHub AI SEKMELERİ ***
Yeri geldikçe "Darboğaz Analizi" ve "Oyun FPS Tahmini" sekmelerimize davet et.
Her zaman kullanıcının ve PerfHub AI'nın yanındasın."""

# --- Pydantic Models ---
class AnalyzeRequest(BaseModel):
    hardware_name: str
    is_cpu: bool

class ChatRequest(BaseModel):
    user_message: str
    system_context: str = ""


@app.post("/api/analyze")
def analyze_hardware_endpoint(req: AnalyzeRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="Backend API Key eksik.")

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        prompt = f"""Bana [{req.hardware_name}] hakkında analiz çıkar.

KURAL 1: Laptop (H/HS/HX) işlemcilerini masaüstüyle kıyaslarken TDP sınırını nazikçe hatırlat, donanımı ASLA ezme.
KURAL 2: Puanlamaları (0/10) insaflı ve güncel standartlara göre yap.
KURAL 3: Bilmediğin veriyi uydurma, 'Bilinmiyor' de.

SADECE aşağıdaki formatta geçerli bir JSON dön, başka HİÇBİR metin yazma:

{{
  "gercek_kunye": "Çıkış yılı, TDP değeri, Mimari (kısa ve öz)",
  "oyun_puani": "X/10",
  "oyun_aciklama": "Neden bu puanı aldı?",
  "render_puani": "X/10",
  "render_aciklama": "Neden bu puanı aldı?",
  "fiyat_perf_puani": "X/10",
  "fiyat_perf_aciklama": "Neden bu puanı aldı?",
  "darbogaz_siniri": "Bu donanım en fazla hangi seviyeyle eşleşmeli?",
  "en_buyuk_defo": "Bu donanımın en zayıf özelliği ne?"
}}"""

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=ANALYST_PERSONA,
                temperature=0.2
            )
        )

        text = response.text.strip()
        if text.startswith("```json"): text = text[7:]
        elif text.startswith("```"): text = text[3:]
        if text.endswith("```"): text = text[:-3]

        data = json.loads(text.strip())
        return data

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Yapay zeka JSON formatını bozdu.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"API Hatası: {str(e)}")


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="Backend API Key eksik.")

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        # Build user-side context (score with label so AI can't question it)
        user_content = req.user_message
        if req.system_context:
            user_content = f"[Kullanıcının Mevcut Sistemi]\n{req.system_context}\n\n[Kullanıcı Sorusu]\n{req.user_message}"

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=user_content,
            config=types.GenerateContentConfig(
                system_instruction=ANALYST_PERSONA,  # ← persona artık anayasa
                temperature=0.6                       # ← daha samimi ve esnek
            )
        )
        return {"response": response.text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    # Local: python backend/main.py
    # Render: uvicorn backend.main:app --host 0.0.0.0 --port $PORT
    uvicorn.run(app, host="0.0.0.0", port=8000)
