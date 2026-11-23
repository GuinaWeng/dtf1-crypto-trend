
import requests

url = "http://localhost:11434/api/generate"

payload = {
    "model": "qwen2.5:3b",
    "prompt": """
    Classify the sentiment of this cryptocurrency news:

    Bitcoin rises sharply after institutional investors
    increase their holdings.

    Return only one label:
    Positive, Neutral, or Negative.
    """,
    "stream": False
}

response = requests.post(url, json=payload, timeout=120)

print(response.json()["response"])
