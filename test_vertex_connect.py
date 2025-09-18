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
    with open(creds_path, "r") as f:
        creds = json.load(f)
    print("Service account email:", creds.get("client_email"))

try:
    simple_sentences = [
        {"text": "The earth orbits the sun.", "start": 0, "end": 25}
    ]

    result = call_gemini_with_json(user_sentences=simple_sentences, available_articles=[])
    print("✅ Vertex AI Response:")
    print("Raw response:", result)
    # print(json.dumps(result, indent=2))
except Exception as e:
    # Print full exception for debugging
    import traceback
    print("❌ Vertex/Gemini call failed:", str(e))
    traceback.print_exc()
