import json
from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)

PERSONA_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "persona": {
            "type": "STRING",
            "enum": [
                "Technical Expert",
                "Frustrated User",
                "Business Executive"
            ]
        },
        "confidence": {
            "type": "NUMBER"
        },
        "reasoning": {
            "type": "STRING"
        }
    },
    "required": [
        "persona",
        "confidence",
        "reasoning"
    ]
}


def classify_persona(user_message: str) -> dict:

    system_prompt = """
You are a customer persona classifier.

Classify the user into ONLY ONE category.

Technical Expert:
- APIs
- authentication
- logs
- debugging
- integrations
- configurations

Frustrated User:
- complaints
- urgency
- emotional language
- frustration

Business Executive:
- timelines
- business impact
- revenue
- operations
- ROI

Return valid JSON only.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_schema=PERSONA_SCHEMA,
            response_mime_type="application/json",
            temperature=0.1
        )
    )

    return json.loads(response.text)