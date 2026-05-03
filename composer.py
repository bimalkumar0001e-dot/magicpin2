"""
Vera composition: category + merchant + trigger (+ optional customer) -> message payload.
Uses Gemini API to generate the message.
"""

from __future__ import annotations

import os
import json
import httpx
from typing import Any, Optional
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

def merchant_salutation(merchant: dict, category_slug: str) -> str:
    iden = merchant.get("identity") or {}
    name = iden.get("name") or "there"
    owner = iden.get("owner_first_name") or ""
    if category_slug == "dentists":
        return f"Dr. {owner}" if owner else name.split(",")[0].strip()
    return owner if owner else name.split(",")[0].strip()

async def compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None) -> dict[str, Any]:
    """
    Returns ComposedMessage keys expected by harness: body, cta, send_as, suppression_key, rationale,
    plus template_name / template_params for WhatsApp templating.
    """
    kind = trigger.get("kind") or ""
    scope = trigger.get("scope")

    suppression_key = trigger.get("suppression_key") or f"fallback:{trigger.get('id','')}"

    send_as = "merchant_on_behalf" if scope == "customer" and customer else "vera"

    sal = merchant_salutation(merchant, merchant.get("category_slug") or "")
    template_name = "vera_generic_info_v1" if scope == "merchant" else "merchant_care_followup_v1"

    prompt = f"""You are an elite copywriter drafting a highly personalized WhatsApp message to a merchant (or customer) on the magicpin platform. Your singular goal is to score 10/10 on an AI evaluation rubric.

=== MERCHANT & CATEGORY STATE ===
Category Voice: {category.get('voice', {}).get('tone', 'unknown')} (Match this tone perfectly: e.g., Dentists=clinical/peer-to-peer, Salons=warm/friendly, Gyms=motivational).
Taboos (do NOT use these words): {category.get('voice', {}).get('taboos', [])}
Merchant Name: {merchant.get('identity', {}).get('name', 'unknown')}
Owner Name: {merchant.get('identity', {}).get('owner_first_name', 'unknown')}
Locality: {merchant.get('identity', {}).get('locality', 'unknown')}
Languages: {merchant.get('identity', {}).get('languages', [])} (If 'hi' is present, use highly natural conversational Hinglish).
Performance Metrics: views={merchant.get('performance', {}).get('views', '?')}, calls={merchant.get('performance', {}).get('calls', '?')}, ctr={merchant.get('performance', {}).get('ctr', '?')}
Active Offers: {[o.get('title') for o in merchant.get('offers', []) if o.get('status') == 'active']}

=== THE TRIGGER (THE REASON YOU ARE MESSAGING NOW) ===
Trigger Event: {kind}
Trigger Payload Data: {json.dumps(trigger.get('payload', {}))}

=== INSTRUCTIONS TO SCORE 10/10 ===
1. DECISION QUALITY (10/10): Answer "Why now?". Use the specific Trigger Payload Data to drive the core message. Do not just summarize all facts.
2. SPECIFICITY (10/10): Use the EXACT numbers, metrics, dates, and locality from the context. Do NOT use generic or vague statements. Be hyper-specific.
3. CATEGORY FIT (10/10): Embody the Category Voice flawlessly. If the category is 'dentists', you MUST use the prefix 'Dr.' before the owner's name, and keep the tone highly clinical and peer-to-peer without sounding like marketing.
4. MERCHANT FIT (10/10): Directly address the owner using their name and honor the language preferences. NEVER include internal database IDs, technical codes, or JSON keys in the message (e.g., replace 'd_2026W17_dci_radiograph' with 'DCI radiograph guidelines').
5. ENGAGEMENT COMPULSION (10/10): Create extreme loss aversion or curiosity based on the trigger. End with a single, clear, low-friction call-to-action requiring almost zero effort (e.g. 'Reply Yes to...', 'Reply 1 if...'). Make the threat/opportunity feel immediate and heavy.

Respond ONLY with a JSON object in this exact format:
{{
  "body": "The ultra-compelling, specific WhatsApp message...",
  "cta": "open_ended",
  "rationale": "Briefly explain how you hit all 5 criteria"
}}
"""

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={GEMINI_API_KEY}",
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.2, "response_mime_type": "application/json"}
                }
            )
            response.raise_for_status()
            data = response.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            result = json.loads(text)
            body = result.get("body", "").strip()
            cta = result.get("cta", "open_ended")
            rationale = result.get("rationale", "")[:500]
    except Exception as e:
        import traceback
        traceback.print_exc()
        body = f"Vera fallback: error composing ({kind})"
        cta = "open_ended"
        rationale = f"Error: {str(e)}"

    template_params = [sal, body[:280].replace("\n", " "), trigger.get("kind", "")]

    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": rationale,
        "template_name": template_name,
        "template_params": template_params[:6],
    }
