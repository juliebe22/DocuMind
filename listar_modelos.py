
from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Chave da API não encontrada no arquivo .env")
    exit()

client = genai.Client(api_key=api_key)

print("\nMODELOS DISPONÍVEIS PARA GERAÇÃO DE TEXTO:\n")

for model in client.models.list():
    if "generateContent" in (model.supported_actions or []):
        print(model.name)
