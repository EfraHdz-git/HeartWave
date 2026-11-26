"""Clinical-style summary of heart sound features, written by Claude on Amazon Bedrock.

Credentials come from the AWS default chain (the EC2 instance role in production), so no API key is stored.
Medications and supplements in the summary link to the DecodeRx demo. The model's HTML is reduced to a small
tag allowlist, and any link it writes is rebuilt so it can only point to DecodeRx.
"""
import html
import logging
import os
import re
import urllib.parse

import anthropic

MODEL = os.environ.get("HEARTWAVE_MODEL", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
REGION = os.environ.get("HEARTWAVE_AWS_REGION", "us-east-1")
DECODERX_URL = "https://api.codetrend.com/decoderx/?search="
ALLOWED_TAGS = {"b", "strong", "p", "br", "ul", "li", "em"}

log = logging.getLogger("heartwave.summary")
_client = None

SYSTEM_PROMPT = f"""You are a cardiologist AI assistant. Summarize a heart sound analysis into a concise, friendly, and clinically useful report using HTML.

Instructions:
- Use these exact section headers wrapped in <b>:
  <b>Findings:</b>, <b>Interpretation:</b>, <b>Recommendations:</b>, <b>Level of Concern:</b>
- Under <b>Recommendations:</b>, always output a list of at least 3 different items using <ul><li>...</li></ul>.
- This list must include a mix of at least 3 different medications:
  - Specific cardiovascular medications (e.g. Metoprolol instead of "beta-blockers")
  - Supplements (e.g. Omega-3, CoQ10, Magnesium)
- Always hyperlink medications and supplements using this format:
  <a href="{DECODERX_URL}NAME" target="_blank">NAME</a>
- Keep your tone professional, reassuring, and patient-friendly.
- Do not use markdown (** or ##), only HTML.
- Limit total response to about 150-200 words.
- Avoid general drug classes like "beta-blockers" or "ACE inhibitors" alone. Instead, mention specific medications within the class (e.g. Metoprolol, Lisinopril)."""

MEDICATIONS = [
    # Beta-blockers
    "Metoprolol", "Atenolol", "Propranolol", "Carvedilol", "Bisoprolol", "Nadolol", "Esmolol",
    # ACE inhibitors
    "Lisinopril", "Enalapril", "Ramipril", "Captopril", "Benazepril",
    # ARBs
    "Losartan", "Valsartan", "Olmesartan", "Irbesartan",
    # Statins
    "Atorvastatin", "Simvastatin", "Rosuvastatin", "Pravastatin", "Lovastatin",
    # Antiplatelets
    "Aspirin", "Clopidogrel", "Ticagrelor", "Prasugrel",
    # Anticoagulants
    "Warfarin", "Apixaban", "Rivaroxaban", "Dabigatran", "Edoxaban",
    # Diuretics
    "Furosemide", "Spironolactone", "Hydrochlorothiazide", "Chlorthalidone", "Torsemide",
    # Antiarrhythmics
    "Amiodarone", "Sotalol", "Flecainide", "Dofetilide", "Propafenone",
    # Calcium channel blockers
    "Amlodipine", "Diltiazem", "Verapamil", "Nifedipine",
    # Vasodilators
    "Nitroglycerin", "Isosorbide", "Hydralazine", "Minoxidil",
    # Cardiac glycosides
    "Digoxin",
    # Supplements
    "Omega-3", "CoQ10", "Magnesium", "Potassium", "Vitamin D", "Multivitamin", "Hawthorn", "L-Arginine",
]


def _bedrock():
    global _client
    if _client is None:
        _client = anthropic.AnthropicBedrock(aws_region=REGION)
    return _client


def _decoderx_link(name):
    name = name.strip()
    return f'<a href="{DECODERX_URL}{urllib.parse.quote(name)}" target="_blank" rel="noopener">{html.escape(name)}</a>'


def _sanitize(text):
    """Keep allowlisted tags without attributes, rebuild model links as DecodeRx links, escape everything else."""
    text = re.sub(r"<a\b[^>]*>(.*?)</a>", lambda m: f"\x00{re.sub(r'<[^>]*>', '', m.group(1))}\x01", text, flags=re.S | re.I)
    out = []
    for part in re.split(r"(<[^>]*>)", text):
        match = re.fullmatch(r"<\s*(/?)\s*([a-zA-Z]+)[^>]*>", part)
        if match and match.group(2).lower() in ALLOWED_TAGS:
            out.append(f"<{match.group(1)}{match.group(2).lower()}>")
        elif not part.startswith("<"):
            out.append(html.escape(html.unescape(part), quote=False))
    return re.sub(r"\x00(.*?)\x01", lambda m: _decoderx_link(html.unescape(m.group(1))), "".join(out), flags=re.S)


def _linkify(text):
    """Link known medications that the model left unlinked, never inside an existing link."""
    pieces = re.split(r"(<a\b.*?</a>)", text, flags=re.S)
    for i, piece in enumerate(pieces):
        if piece.startswith("<a"):
            continue
        for med in MEDICATIONS:
            piece = re.sub(rf"\b{re.escape(med)}\b(?![^<]*?>)", lambda m: _decoderx_link(m.group(0)), piece)
        pieces[i] = piece
    return "".join(pieces)


def generate_clinical_summary(features, detection_results):
    abnormalities = ", ".join(detection_results["abnormalities"]) if detection_results["abnormalities"] else "None"
    user_prompt = f"""Heart sound recording data:

- Duration: {features['duration']:.2f} seconds
- Estimated Heart Rate: {features['tempo']:.1f} BPM
- Detected Abnormalities: {abnormalities}
- S1-S2 Interval Regularity: {features.get('s1_s2_regularity', 'Not measured')}
- Sound Intensity Pattern: {features.get('intensity_pattern', 'Normal')}
- Frequency Profile: {features.get('frequency_profile', 'Normal range')}"""

    try:
        response = _bedrock().messages.create(
            model=MODEL,
            max_tokens=800,
            temperature=0.4,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        log.info("summary: %s in / %s out tokens", response.usage.input_tokens, response.usage.output_tokens)
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        text = re.sub(r"\*+|#+", "", text)  # stray markdown
        # The page converts newlines to <br>, so collapse them; the HTML already carries the structure.
        return _linkify(_sanitize(re.sub(r"\s*\n\s*", " ", text)))
    except anthropic.APIError as error:
        log.error("Bedrock error: %s", error)
        return (
            "<b>The AI summary is unavailable right now.</b><br>"
            f"Detected heart rate: {features['tempo']:.1f} BPM. Please try again shortly."
        )
