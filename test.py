import os
from dotenv import load_dotenv
import requests
import json

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
print("API Key loaded:", api_key)

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}

data = {
    "model": "openai/gpt-4o",
    "max_tokens": 500,  # Limit the token usage
    "messages": [
        {
            "role": "user",
            "content": "What are the primary habits mentioned in Atomic Habits by James Clear?"
        }
    ]
}

response = requests.post(
    url="https://openrouter.ai/api/v1/chat/completions",
    headers=headers,
    data=json.dumps(data)
)

print("Status code:", response.status_code)
print("Response:", response.text)
