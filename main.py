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

# Allow requests from the desktop app (or anywhere for a public API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# --- Pydantic Models for requests ---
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
        
        prompt = f"""
Sen acımasız, %100 objektif ve gerçekçi bir Senior Donanım Mühendisisin. Amacın kullanıcıyı mutlu etmek değil, piyasadaki fiziksel kurallara (TDP, mimari, PCIe hatları) dayanarak acı gerçekleri söylemektir.

Bana [{req.hardware_name}] hakkında analiz çıkar. Ancak şu KATI KURALLARA kesinlikle uymak zorundasın:

KURAL 1 (Darboğaz): Asla mobil bir işlemcinin (H/HS/HX serisi) masaüstü amiral gemisi (örn: RTX 4080/4090) ekran kartlarını %100 besleyebileceğini söyleme. Fiziksel sınırları ve güç tüketim (TDP) limitlerini hesaba katarak maksimum hangi kartı ucu ucuna besleyeceğini dürüstçe yaz.
KURAL 2 (Puanlama): Puanlamaları (0/10) güncel standartlara göre acımasızca yap. Bir donanım render'da 10/10 alsa bile, eğer oyun ekosistemi veya optimizasyonu yoksa (örn: Apple M serisi) oyun puanını düşük ver.
KURAL 3 (Uydurma): Bilmediğin veya resmi olarak var olmayan bir veriyi (örneğin sadece laptop içinde satılan bir mobil çipin tekil raf fiyatını) uydurma. 'Bilinmiyor' veya 'Sistemle gelir' de.

Bu kurallar ışığında bana SADECE aşağıdaki formatta geçerli bir JSON dön. Başka hiçbir açıklama metni yazma:

{{
  "gercek_kunye": "Çıkış yılı, TDP değeri, Mimari (Kısa ve öz)",
  "oyun_puani": "X/10",
  "oyun_aciklama": "Neden bu puanı aldı?",
  "render_puani": "X/10",
  "render_aciklama": "Neden bu puanı aldı?",
  "fiyat_perf_puani": "X/10",
  "fiyat_perf_aciklama": "Neden bu puanı aldı?",
  "darbogaz_siniri": "Bu donanım en fazla hangi seviyeyle eşleşmeli? (Gerçekçi)",
  "en_buyuk_defo": "Bu donanımın en kötü özelliği ne?"
}}
"""
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2)
        )
        
        text = response.text.strip()
        if text.startswith("```json"): text = text[7:]
        elif text.startswith("```"): text = text[3:]
        if text.endswith("```"): text = text[:-3]
        
        data = json.loads(text.strip())
        return data
        
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Yapay zeka analiz formatı bozdu.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"API Hatası: {str(e)}")

@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="Backend API Key eksik.")

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        
        sys_prompt = """Sen acımasız, %100 objektif ve gerçekçi bir Senior Donanım Mühendisisin. 
Kullanıcıya yardımcı oluyorsun ama donanım gerçekleri konusunda asla taviz vermiyorsun. 
Eğer kullanıcının sistemi kötüyse veya darboğaz varsa bunu dürüstçe yüzüne vur."""

        if req.system_context:
            sys_prompt += f"\n\nKullanıcının Mevcut Sistemi:\n{req.system_context}"

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[sys_prompt, req.user_message],
            config=types.GenerateContentConfig(temperature=0.5)
        )
        return {"response": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Çalıştırmak için: python backend/main.py
    uvicorn.run(app, host="0.0.0.0", port=8000)
