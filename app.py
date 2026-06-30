from flask import Flask, request, jsonify, send_from_directory
import os
import json
import requests
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

app = Flask(__name__, static_folder="static")
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "llama-3.3-70b-versatile"

today_str = datetime.now().strftime("%A, %B %d, %Y")

# Load the same data.json that index.html uses, so the chatbot
# and the website are ALWAYS showing the same information.
DATA_PATH = os.path.join(os.path.dirname(__file__), "data.json")
with open(DATA_PATH, "r", encoding="utf-8") as f:
    COLLEGE_DATA = json.load(f)

GENERAL = COLLEGE_DATA["general"]
DEPARTMENTS = COLLEGE_DATA["departments"]

# Map keywords that might appear in a question to the department key in data.json
DEPT_KEYWORDS = {
    "cse": ["cse", "computer science", "computer engineering"],
    "ece": ["ece", "electronics and communication", "electronics & communication"],
    "eee": ["eee", "electrical", "electronics and electrical"],
    "mech": ["mech", "mechanical"],
    "civil": ["civil"],
    "it": [" it ", "information technology", "it department", "it dept"],
}


def find_relevant_departments(text):
    """Look at the user's message and figure out which department(s), if any,
    they're asking about. Returns a list of department keys."""
    text_lower = " " + text.lower() + " "
    matched = []
    for dept_key, keywords in DEPT_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                matched.append(dept_key)
                break
    return matched


def build_department_block(dept_key):
    """Turn one department's data into short plain text for the AI."""
    d = DEPARTMENTS[dept_key]
    lines = [
        f"{d['title']} ({d['dept']}):",
        f"- Intake: {d['intake']} seats | Faculty: {d['faculty_count']} | Placement: {d['placement']}",
        f"- HOD: {d['hod']}",
        "- Faculty members:",
    ]
    for fac in d["faculty"]:
        lines.append(
            f"  * {fac['name']} ({fac['role']}, {fac['exp']} yrs exp, {fac['qual']}) "
            f"- teaches: {', '.join(fac['subjects'])} - email: {fac['email']}, phone: {fac['phone']}"
        )
    return "\n".join(lines)


def build_general_block():
    g = GENERAL
    return (
        f"College: {g['name']}\n"
        f"Location: {g['location']}\n"
        f"Established: {g['established']}\n"
        f"Phone: {g['phone']} | Email: {g['email']}\n"
        f"Affiliation: {g['affiliation']}\n"
        f"Accreditation: {g['accreditation']}\n"
        f"Students: {g['students']} | Faculty: {g['faculty_total']} | Placement Rate: {g['placement_rate']}\n"
        f"Years of Excellence: {g['years_of_excellence']}\n"
        f"Admissions open: {g['admissions_open']} (apply before {g['apply_before']})\n"
        f"PhD admissions: {g['phd_admissions']}\n"
        f"Facilities: {', '.join(g['facilities'])}\n"
        f"All departments offered: {', '.join(d['title'] for d in DEPARTMENTS.values())}"
    )


def build_system_prompt(user_text):
    """Builds a SHORT prompt: general info is always included (it's small),
    plus ONLY the department(s) the question is actually about.
    This keeps every request small, fast, and always in sync with index.html."""
    relevant_depts = find_relevant_departments(user_text)

    parts = [
        f"You are the official chatbot assistant for NSRIT.",
        f"Today's date is {today_str}.",
        "ONLY answer using the data below. Never guess or make up information. "
        "If something is not listed, say 'Please contact the college office for this information.'",
        "Give COMPLETE and DETAILED answers. When someone asks about a faculty member, "
        "department, or HOD, include ALL available details you have for them - full name, "
        "role, years of experience, qualification, subjects taught, email and phone - not just "
        "one or two facts. Do not shorten or summarize unless the user specifically asks for a brief answer.",
        "Be polite and well-organized (use short lists when listing multiple facts).",
        "",
        "=== GENERAL COLLEGE INFO ===",
        build_general_block(),
    ]

    if relevant_depts:
        parts.append("")
        parts.append("=== RELEVANT DEPARTMENT INFO ===")
        for dept_key in relevant_depts:
            parts.append(build_department_block(dept_key))
    else:
        # No specific department detected - mention department names only
        # (not full faculty lists) so general "which departments do you have"
        # questions can still be answered without bloating the prompt.
        parts.append("")
        parts.append(
            "Note: the user has not asked about a specific department, so only "
            "department names/seats are listed above. If they ask about a "
            "specific department's faculty/HOD, that detail will be provided next turn."
        )

    return "\n".join(parts)


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/data.json")
def serve_data():
    # So index.html (and anything else) can fetch the same data the chatbot uses.
    return send_from_directory(os.path.dirname(__file__), "data.json")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    messages = data.get("messages", [])

    if not GROQ_API_KEY:
        return jsonify({"error": "GROQ_API_KEY not set on server"}), 500

    # Figure out what's relevant using only USER messages (never the
    # assistant's own replies, which repeat department names and would
    # otherwise make every topic ever discussed stick around forever).
    #
    # Rule: if the latest user message itself names a department, use ONLY
    # that message - a new question about Mechanical should never also pull
    # in ECE or CSE just because they were asked about earlier in the chat.
    # Only fall back to the previous user message when the latest one names
    # no department at all (e.g. a short follow-up like "how many years
    # experience does he have"), so that case still resolves correctly.
    user_messages = [
        m.get("content", "") for m in messages
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    if not user_messages:
        recent_text = ""
    else:
        latest_user_msg = user_messages[-1]
        if find_relevant_departments(latest_user_msg):
            recent_text = latest_user_msg
        elif len(user_messages) >= 2:
            recent_text = user_messages[-2] + " " + latest_user_msg
        else:
            recent_text = latest_user_msg

    system_prompt = build_system_prompt(recent_text)

    # Drop any system message the frontend sent (e.g. from index.html's old
    # inline prompt) - we build our own short one from data.json instead.
    # Also cap how much history we resend: a long chat session would otherwise
    # keep growing the payload forever until it eventually gets rejected.
    cleaned_messages = [m for m in messages if m.get("role") != "system"][-8:]

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    full_messages = [{"role": "system", "content": system_prompt}] + cleaned_messages

    payload = {
        "model": MODEL,
        "max_tokens": 1536,
        "messages": full_messages,
    }

    resp = requests.post(GROQ_URL, headers=headers, json=payload)

    if resp.status_code != 200:
        return jsonify({"error": resp.text}), resp.status_code

    result = resp.json()
    reply_text = result["choices"][0]["message"]["content"]

    return jsonify({"reply": reply_text})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
