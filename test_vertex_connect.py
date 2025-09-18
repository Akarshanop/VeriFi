# test_vertex_connect.py
import os
import json
from dotenv import load_dotenv
from vertex_ai import call_gemini_with_json

load_dotenv()

print("GOOGLE_APPLICATION_CREDENTIALS =", os.getenv("GOOGLE_APPLICATION_CREDENTIALS"))
print("VERTEX_PROJECT =", os.getenv("VERTEX_PROJECT"))
print("VERTEX_REGION =", os.getenv("VERTEX_REGION"))
print("VERTEX_MODEL =", os.getenv("VERTEX_MODEL"))

creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
if not creds_path or not os.path.exists(creds_path):
    print("❌ Credentials file not found at:", creds_path)
else:
    with open(creds_path, "r", encoding="utf-8") as f:
        creds = json.load(f)
    print("Service account email:", creds.get("client_email"))

simple_sentences = [
    {"text": "The earth orbits the sun.", "start": 0, "end": 25},
    {"text": "Will Saudi involve itself if India, Pak go to war again?", "start": 26, "end": 82},
]

try:
    result = call_gemini_with_json(user_sentences=simple_sentences, available_articles=[])
    print("✅ Vertex AI Response (parsed):")
    print(json.dumps(result, indent=2))
except Exception as e:
    import traceback
    print("❌ Vertex/Gemini call failed:", str(e))
    traceback.print_exc()
