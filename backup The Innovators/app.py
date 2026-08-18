import json
import os
import re
import smtplib
import subprocess
import sys
import time
from email.message import EmailMessage

import requests
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    import yt_dlp
    YT_DLP_AVAILABLE = True
except ImportError:
    YT_DLP_AVAILABLE = False

try:
    from googletrans import Translator
    TRANSLATION_AVAILABLE = True
except ImportError:
    TRANSLATION_AVAILABLE = False

app = Flask(__name__, static_folder="static")
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
CORS(app)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

IBM_API_KEY = os.environ.get("IBM_API_KEY", "")
PROJECT_ID = os.environ.get("PROJECT_ID", "d51dec0b-44d6-4382-887e-ce425ceb2b02")
ML_URL = os.environ.get("ML_URL", "https://us-south.ml.cloud.ibm.com")
MODEL_ID = os.environ.get("MODEL_ID", "ibm/granite-3-8b-instruct")
IAM_URL = os.environ.get("IAM_URL", "https://iam.cloud.ibm.com/identity/token")
DEFAULT_REMINDER_EMAIL = "sanikazalte02@gmail.com"
SMTP_HOST = os.environ.get("SMTP_HOST", "")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")

_iam_token_cache = {"token": None, "expires_at": 0}


def get_iam_token() -> str:
    if _iam_token_cache["token"] and time.time() < _iam_token_cache["expires_at"] - 60:
        return _iam_token_cache["token"]

    response = requests.post(
        IAM_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": IBM_API_KEY,
        },
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    _iam_token_cache["token"] = data["access_token"]
    _iam_token_cache["expires_at"] = time.time() + int(data.get("expires_in", 3600))
    return _iam_token_cache["token"]


def call_granite(system_prompt: str, user_message: str, max_tokens: int = 900) -> str:
    if not IBM_API_KEY:
        raise RuntimeError("IBM_API_KEY is missing")

    token = get_iam_token()
    url = f"{ML_URL}/ml/v1/text/generation?version=2023-05-29"
    prompt = f"<|system|>\n{system_prompt}\n<|user|>\n{user_message}\n<|assistant|>\n"

    payload = {
        "model_id": MODEL_ID,
        "project_id": PROJECT_ID,
        "input": prompt,
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": max_tokens,
            "stop_sequences": ["<|user|>", "<|endoftext|>"],
            "repetition_penalty": 1.1,
        },
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    response = requests.post(url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    data = response.json()
    return data["results"][0]["generated_text"].strip()


def normalize_text(value: str) -> str:
    return " ".join(value.replace("\n", " ").split())


def split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def extract_people(text: str):
    seen = []
    for match in re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", text):
        if match not in seen:
            seen.append(match)
    return seen


def detect_deadline(text: str):
    patterns = [
        r"by\s+([A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?)",
        r"by\s+(next\s+week|this\s+week|tomorrow|Friday|Monday|Tuesday|Wednesday|Thursday|Saturday|Sunday)",
        r"due\s+(?:on\s+)?([A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?)",
        r"before\s+([A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return "Not specified"


def summarize_transcript(transcript: str, title: str = "Meeting") -> str:
    cleaned = normalize_text(transcript)
    if not cleaned:
        return f"The {title} discussion had no transcript content available."

    if IBM_API_KEY:
        system = "You are a meeting assistant. Summarize the transcript in 1-2 concise sentences maximum. Focus on the main outcome only. Return only plain text."
        try:
            return call_granite(system, f"Meeting title: {title}\nTranscript: {cleaned}", max_tokens=100)
        except Exception:
            pass

    sentences = split_sentences(cleaned)
    if len(sentences) <= 2:
        return cleaned
    
    # Return only first 1-2 sentences for short summary
    selected = sentences[:1]
    return " ".join(selected)


def extract_key_decisions(transcript: str):
    cleaned = normalize_text(transcript)
    if not cleaned:
        return []

    decisions = []
    for sentence in split_sentences(cleaned):
        lower = sentence.lower()
        if any(keyword in lower for keyword in [
            "we decided",
            "agreed",
            "approved",
            "will launch",
            "will ship",
            "finalized",
            "go ahead",
            "confirmed",
        ]):
            decisions.append(sentence)

    if not decisions:
        candidates = split_sentences(cleaned)
        decisions = candidates[:2]

    return decisions[:3]


def extract_action_items(transcript: str):
    items = []
    for sentence in split_sentences(transcript):
        lower = sentence.lower()
        if not any(keyword in lower for keyword in [
            "will",
            "must",
            "need to",
            "needs to",
            "assigned to",
            "responsible for",
            "follow up",
            "send",
            "prepare",
            "review",
            "update",
            "schedule",
        ]):
            continue

        owner = "Unassigned"
        match = re.search(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b\s+(?:will|must|needs to|need to|is responsible for|is assigned to)\b", sentence)
        if match:
            owner = match.group(1)

        deadline = detect_deadline(sentence)
        task = sentence.strip().rstrip(".")
        items.append({
            "task": task,
            "owner": owner,
            "deadline": deadline,
        })

    if not items:
        for sentence in split_sentences(transcript):
            if len(sentence.split()) > 5:
                items.append({
                    "task": sentence.strip().rstrip("."),
                    "owner": "Unassigned",
                    "deadline": "Not specified",
                })

    return items[:4]


def get_youtube_video_id(link: str):
    if not link:
        return None
    cleaned = link.strip()
    patterns = [
        r"(?:youtube\.com/watch\?v=|youtube\.com/embed/|youtube\.com/v/|youtu\.be/)([A-Za-z0-9_-]{11})",
        r"[?&]v=([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def extract_youtube_transcript(video_url: str):
    video_id = get_youtube_video_id(video_url)
    if not video_id:
        return ""

    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except Exception:
        return ""

    try:
        transcript_list = YouTubeTranscriptApi().fetch(video_id)
        if hasattr(transcript_list, "to_raw_data"):
            entries = transcript_list.to_raw_data()
        else:
            entries = transcript_list

        if isinstance(entries, list):
            text = " ".join(
                item.get("text", "") for item in entries if isinstance(item, dict) and item.get("text")
            )
            return text.strip()

        if hasattr(transcript_list, "_parsed_transcript"):
            text = " ".join(
                item.get("text", "") for item in transcript_list._parsed_transcript if isinstance(item, dict)
            )
            return text.strip()
    except Exception:
        return ""
    return ""


def download_youtube_audio(video_url: str) -> str:
    """Download audio from YouTube video and save as MP3."""
    if not YT_DLP_AVAILABLE:
        return ""
    
    try:
        import yt_dlp
        video_id = get_youtube_video_id(video_url)
        if not video_id:
            return ""
        
        audio_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{video_id}_audio.mp3")
        
        # Skip if already downloaded
        if os.path.exists(audio_path):
            return audio_path
        
        ydl_opts = {
            "format": "bestaudio/best",
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }],
            "outtmpl": os.path.join(app.config["UPLOAD_FOLDER"], f"{video_id}_audio"),
            "quiet": True,
            "no_warnings": True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])
        
        return audio_path
    except Exception:
        return ""


def transcribe_with_whisper(audio_path: str) -> str:
    """Transcribe audio file using OpenAI Whisper."""
    if not WHISPER_AVAILABLE or not os.path.exists(audio_path):
        return ""
    
    try:
        import whisper
        model = whisper.load_model("base")
        result = model.transcribe(audio_path, language="en")
        transcript = result.get("text", "").strip()
        return transcript
    except Exception:
        return ""


def extract_youtube_audio_transcript(video_url: str) -> str:
    """Try to extract audio from YouTube and transcribe using Whisper."""
    if not WHISPER_AVAILABLE or not YT_DLP_AVAILABLE:
        return ""
    
    try:
        # Download audio
        audio_path = download_youtube_audio(video_url)
        if not audio_path:
            return ""
        
        # Transcribe using Whisper
        transcript = transcribe_with_whisper(audio_path)
        return transcript
    except Exception:
        return ""


def normalize_analysis_text(text: str) -> str:
    if not text:
        return ""

    original = text.strip()
    
    # Placeholder patterns that indicate no real meeting content was provided
    placeholder_phrases = [
        "youtube video reference",
        "video transcript could not be extracted",
        "please paste the transcript",
        "upload a text file",
        "recording uploaded",
        "exact transcript was not provided",
    ]
    
    # If text contains these phrases, it means no actual content was provided
    has_placeholder = any(
        phrase.lower() in original.lower() 
        for phrase in placeholder_phrases
    )
    
    if has_placeholder:
        return ""
    
    # Standard normalization for valid content
    cleaned = original
    cleaned = re.sub(r"https?://\S+", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        return ""
    
    # If only filler words and punctuation remain, reject
    # Remove common filler words
    filler_only = re.sub(r"\b(?:so|or|with|the|meeting|notes|and|a|an)\b", " ", cleaned, flags=re.IGNORECASE)
    filler_only = re.sub(r"[^a-zA-Z0-9\s]", " ", filler_only)
    filler_only = re.sub(r"\s+", " ", filler_only).strip()
    
    if not filler_only or len(filler_only) < 3:
        return ""

    return cleaned


def extract_text_from_upload(recording):
    if not recording or not getattr(recording, "filename", None):
        return ""

    name = recording.filename.lower()
    try:
        if name.endswith((".txt", ".md", ".csv", ".json", ".log")):
            data = recording.read()
            if isinstance(data, bytes):
                return data.decode("utf-8", errors="ignore")
            return str(data)
    except Exception:
        return ""
    return ""


def build_meeting_response(title: str, transcript: str):
    transcript_text = normalize_analysis_text(transcript or "")
    transcript_text = normalize_text(transcript_text)
    summary = summarize_transcript(transcript_text, title)
    decisions = extract_key_decisions(transcript_text)
    action_items = extract_action_items(transcript_text)

    return {
        "title": title or "Meeting Summary",
        "summary": summary,
        "key_decisions": decisions,
        "action_items": action_items,
        "status": "success",
    }


def build_email_body(title: str, meeting_response: dict) -> str:
    lines = [
        f"Meeting: {title}",
        "",
        "Summary:",
        meeting_response.get("summary", "No summary available."),
        "",
        "Key decisions:",
    ]

    decisions = meeting_response.get("key_decisions") or []
    if decisions:
        for idx, decision in enumerate(decisions, 1):
            lines.append(f"{idx}. {decision}")
    else:
        lines.append("- No key decisions identified.")

    lines.extend(["", "Action items:"])
    action_items = meeting_response.get("action_items") or []
    if action_items:
        for idx, item in enumerate(action_items, 1):
            owner = item.get("owner", "Unassigned")
            deadline = item.get("deadline", "Not specified")
            lines.append(f"{idx}. {item.get('task', 'Untitled task')} | Owner: {owner} | Deadline: {deadline}")
    else:
        lines.append("- No action items identified.")

    return "\n".join(lines)


def send_email_reminder(recipient: str, title: str, meeting_response: dict):
    if not recipient:
        return {"sent": False, "message": "No recipient email provided."}

    if not SMTP_HOST or not SMTP_USER or not SMTP_PASSWORD:
        app.logger.warning("SMTP is not configured; skipping reminder email for %s", recipient)
        return {"sent": False, "message": "SMTP not configured; reminder was not sent."}

    subject = f"Reminder: {title}"
    body = build_email_body(title, meeting_response)

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = SMTP_USER
    msg["To"] = recipient
    msg.set_content(body)

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.send_message(msg)
        return {"sent": True, "message": f"Reminder email sent to {recipient}."}
    except Exception as exc:
        app.logger.exception("Failed to send reminder email")
        return {"sent": False, "message": str(exc)}


def translate_response(response: dict, target_language: str) -> dict:
    """Translate meeting response to target language."""
    if not TRANSLATION_AVAILABLE or target_language == "en":
        return response
    
    try:
        translator = Translator()
        lang_map = {
            "hindi": "hi",
            "marathi": "mr",
            "english": "en",
            "spanish": "es",
            "french": "fr",
            "german": "de",
            "chinese": "zh-cn",
            "japanese": "ja",
        }
        
        target_lang = lang_map.get(target_language.lower(), target_language)
        
        # Translate summary
        if "summary" in response:
            response["summary"] = translator.translate(response["summary"], src_language="en", dest_language=target_lang).text
        
        # Translate title
        if "title" in response:
            response["title"] = translator.translate(response["title"], src_language="en", dest_language=target_lang).text
        
        # Translate key decisions
        if "key_decisions" in response:
            response["key_decisions"] = [
                translator.translate(decision, src_language="en", dest_language=target_lang).text
                for decision in response["key_decisions"]
            ]
        
        # Translate action items
        if "action_items" in response:
            for item in response["action_items"]:
                if "task" in item:
                    item["task"] = translator.translate(item["task"], src_language="en", dest_language=target_lang).text
                if "owner" in item and item["owner"] != "Unassigned":
                    item["owner"] = translator.translate(item["owner"], src_language="en", dest_language=target_lang).text
        
        return response
    except Exception:
        return response


@app.route("/api/analyze-meeting", methods=["POST"])
def analyze_meeting():
    payload = request.get_json(force=True, silent=True) or {}
    if not payload and request.form:
        payload = request.form.to_dict()

    title = (payload.get("title") or "Meeting Summary").strip()
    transcript = (payload.get("transcript") or payload.get("text") or "").strip()
    youtube_link = (payload.get("youtube_link") or payload.get("video_url") or "").strip()
    email = (payload.get("email") or "").strip() or DEFAULT_REMINDER_EMAIL
    send_email_flag = str(payload.get("send_email", "false")).lower() in {"true", "1", "yes", "y"}
    language = (payload.get("language") or "english").strip().lower()

    recording = None
    if request.files and "recording" in request.files:
        recording = request.files["recording"]

    if recording and recording.filename:
        safe_name = os.path.basename(recording.filename)
        upload_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
        recording.save(upload_path)
        if not transcript:
            transcript = (
                f"Recording uploaded: {safe_name}. "
                "The exact transcript was not provided, so the analysis is based on the meeting notes available in the request."
            )

    if recording and recording.filename:
        file_text = extract_text_from_upload(recording)
        if file_text:
            transcript = transcript + (" " if transcript else "") + file_text

    if youtube_link:
        video_id = get_youtube_video_id(youtube_link)
        
        # First, try to get captions
        extracted_video_text = extract_youtube_transcript(youtube_link)
        
        # If no captions, try Whisper transcription
        if not extracted_video_text and WHISPER_AVAILABLE and YT_DLP_AVAILABLE:
            app.logger.info("No captions found, attempting Whisper transcription...")
            extracted_video_text = extract_youtube_audio_transcript(youtube_link)
        
        if extracted_video_text:
            transcript = transcript + (" " if transcript else "") + extracted_video_text
        elif video_id:
            transcript = transcript + (" " if transcript else "") + (
                f"YouTube video reference: https://youtu.be/{video_id}. "
                "The video transcript could not be extracted automatically, so please paste the transcript or upload a text file with the meeting notes."
            )
        else:
            transcript = transcript + (" " if transcript else "") + f"YouTube link provided: {youtube_link}."

    transcript = normalize_analysis_text(transcript)
    if not transcript:
        return jsonify({"error": "We could not extract the meeting content from that link. Please paste the transcript or upload a text file with the meeting notes."}), 400

    try:
        meeting_response = build_meeting_response(title, transcript)
        if youtube_link:
            video_id = get_youtube_video_id(youtube_link)
            meeting_response["video_reference"] = {
                "source": youtube_link,
                "video_id": video_id,
            }
        email_result = {"sent": False, "message": "Reminder email not requested."}
        if send_email_flag:
            email_result = send_email_reminder(email, title, meeting_response)
            meeting_response["email"] = {"recipient": email, "status": email_result}
        else:
            meeting_response["email"] = {"recipient": email, "status": email_result}
        
        # Apply translation if requested
        if language != "english":
            meeting_response = translate_response(meeting_response, language)
        
        return jsonify(meeting_response)
    except Exception as exc:  # pragma: no cover
        return jsonify({"error": str(exc)}), 500


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
