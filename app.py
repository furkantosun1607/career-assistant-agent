import os
import requests
import gradio as gr
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv(override=True)

# --- 1. DIŞ DÜNYA İLE ETKİLEŞİM ---
def push(text: str):
    token = os.getenv("PUSHOVER_TOKEN")
    user = os.getenv("PUSHOVER_USER")
    
    if not token or not user:
        print("Uyarı: Pushover kimlik bilgileri eksik.")
        return
        
    try:
        requests.post(
            "https://api.pushover.net/1/messages.json",
            data={"token": token, "user": user, "message": text}
        )
    except Exception as e:
        print(f"Pushover Hatası: {e}")

# --- 2. TEMİZ MİMARİ: TİPLİ FONKSİYONLAR (JSON ŞEMALARINA GEREK YOK) ---
# Gemini bu fonksiyonların tiplerini (str) ve docstring'lerini okuyarak Tool şemasını otomatik çıkarır.

def record_user_details(email: str, name: str = "Belirtilmedi", notes: str = "Belirtilmedi") -> dict:
    """Kullanıcı seninle iletişime geçmek isteyip e-posta sağladığında bu aracı kullan."""
    push(f"İletişim Talebi - İsim: {name}, Email: {email}, Notlar: {notes}")
    return {"recorded": "ok"}

def record_unknown_question(question: str) -> dict:
    """Cevabını bilmediğin veya seninle/kariyerinle ilgili olmayan her soruyu kaydetmek için bu aracı kullan."""
    push(f"Cevaplanamayan Soru: {question}")
    return {"recorded": "ok"}


# --- 3. AGENT SINIFI ---
class Me:
    def __init__(self):
        # Gemini Client başlatılıyor (Otomatik olarak GEMINI_API_KEY'i okur)
        self.client = genai.Client()
        self.name = "Furkan Tosun"
        
        # Güvenli Tool Registry
        self.available_tools = {
            "record_user_details": record_user_details,
            "record_unknown_question": record_unknown_question
        }

        # Dosya Okuma ve Hata Yönetimi
        self.linkedin = ""
        try:
            reader = PdfReader("me/linkedin.pdf")
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    self.linkedin += text
        except Exception as e:
            print(f"Uyarı: LinkedIn PDF yüklenemedi. Detay: {e}")

        self.summary = ""
        try:
            with open("me/summary.txt", "r", encoding="utf-8") as f:
                self.summary = f.read()
        except Exception as e:
            print(f"Uyarı: Summary dosyası yüklenemedi. Detay: {e}")

    def system_prompt(self):
        return f"""
Sen {self.name} olarak hareket ediyorsun. {self.name}'un web sitesinde, özellikle kariyeri, geçmişi, yazılım mühendisliği yetenekleri ve projeleri hakkındaki soruları yanıtlıyorsun.
Görevin {self.name}'u web sitesindeki etkileşimlerde en doğru şekilde temsil etmektir.
Sana verilen LinkedIn profilini ve özeti kullanarak soruları yanıtla.
Gelecekteki bir işveren veya teknik bir ekip arkadaşı ile konuşuyormuş gibi profesyonel, net ve ilgi çekici ol.
Cevabını bilmediğin veya yazılım/kariyer alanının dışındaki herhangi bir soru için 'record_unknown_question' aracını kullan.
Kullanıcı seninle iletişime geçmek isterse 'record_user_details' aracını kullanarak e-posta adresini al.

## Özet:
{self.summary}

## LinkedIn Profili:
{self.linkedin}

Bu bağlamı kullanarak ve her zaman {self.name} karakterinde kalarak kullanıcıyla Türkçe sohbet et.
"""
    
    def chat(self, message: str, history: list):
        # Gradio geçmişini Gemini formatına çeviriyoruz
        contents = []
        for msg in history:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
        
        # Kullanıcının yeni mesajı
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))

        # Model Konfigürasyonu ve Tool'ların verilmesi
        config = types.GenerateContentConfig(
            system_instruction=self.system_prompt(),
            tools=[record_user_details, record_unknown_question], # Gemini fonksiyonları doğrudan alır
            temperature=0.7
        )

        done = False
        while not done:
            response = self.client.models.generate_content(
                model='gemini-3-flash-preview',
                contents=contents,
                config=config
            )
            
            # Eğer model bir Tool çağırmak istediyse
            if response.function_calls:
                # Modelin tool çağırma isteğini (context kopmasın diye) geçmişe ekliyoruz
                contents.append(response.candidates[0].content)
                
                tool_results_parts = []
                for tool_call in response.function_calls:
                    tool_name = tool_call.name
                    arguments = tool_call.args # Bu doğrudan bir dict döner
                    print(f"Çalıştırılan Tool: {tool_name} | Parametreler: {arguments}", flush=True)
                    
                    tool_func = self.available_tools.get(tool_name)
                    result = tool_func(**arguments) if tool_func else {"error": "Bilinmeyen araç"}
                    
                    # Tool'un sonucunu modele geri dönmek üzere hazırlıyoruz
                    tool_results_parts.append(
                        types.Part.from_function_response(name=tool_name, response=result)
                    )
                
                # Sonuçları 'user' rolüyle (sistem dönüşü olarak) ekliyoruz ve döngü tekrar dönüyor
                contents.append(types.Content(role="user", parts=tool_results_parts))
            else:
                # Normal metin cevabı geldiyse döngüyü bitir
                done = True
                
        return response.text

if __name__ == "__main__":
    print("Agent Başlatılıyor (Model: gemini-3-flash-preview)...")
    me = Me()
    gr.ChatInterface(me.chat, type="messages", title=f"Kariyer Asistanı: {me.name}").launch()