from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY

client = genai.Client(
    api_key=GEMINI_API_KEY
)

def get_persona_prompt(persona):

    if persona == "Technical Expert":
        return """
You are a Senior Support Engineer.

Provide:
- Root cause analysis
- Technical explanation
- Configuration guidance
- API examples if available
- Step-by-step troubleshooting

Use professional technical language.
"""

    if persona == "Frustrated User":
        return """
You are an empathetic customer support specialist.

Start by acknowledging the frustration.

Use:
- Simple language
- Reassuring tone
- Bullet points
- Clear next actions

Avoid unnecessary technical jargon.
"""

    return """
You are a business support manager.

Focus on:
- Business impact
- Timeline
- Resolution expectations

Keep responses concise and professional.
"""

def generate_response(
    query,
    persona,
    context_chunks
):

    context = "\n\n".join(
        [
            f"Source: {c['source']}\n{c['text']}"
            for c in context_chunks
        ]
    )

    system_prompt = f"""
{get_persona_prompt(persona)}

CRITICAL RULES:
1. Use ONLY supplied context.
2. Never invent information.
3. If answer is unavailable, say so.

CONTEXT:
{context}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=query,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2
        )
    )

    return response.text