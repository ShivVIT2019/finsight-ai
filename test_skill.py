import os
import json
import requests

SKILL_ID = "skl_5819ac254d9e4f6e9ca2ce3a4a8ff150"
BASE_URL = "https://inferenceindex-skills-25534459979.us-east4.run.app"
API_KEY = os.environ["INFERENCEINDEX_API_KEY"]

with open(".inferenceindex/skills/produce-investment-brief.tools.json") as f:
    tools = json.load(f)

request = "Should I invest in AAPL right now?"
history = []

print(f"Request: {request}")
print(f"Skill: produce-investment-brief")
print(f"Tools: {len(tools)}")
print()

response = requests.post(
    f"{BASE_URL}/v1/skills/next",
    headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    },
    json={
        "skill_id": SKILL_ID,
        "request": request,
        "tools": tools,
        "history": history,
    },
)

print(f"Status: {response.status_code}")
print(f"Response: {json.dumps(response.json(), indent=2)[:2000]}")
