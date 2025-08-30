# app.py
import os
import uuid
import logging
import tempfile
from flask import Flask, request, jsonify, send_file, send_from_directory
from werkzeug.utils import secure_filename
from gtts import gTTS
from pydub import AudioSegment

from utils import (
    load_text_from_file,
    split_into_chunks,
    sentiment_mood,
    merge_audio_files,
    mix_with_bgm,
    safe_filename,
    clean_text,
)

# ---------- Configuration ----------
BASE_DIR = os.path.dirname(__file__)
AUDIO_DIR = os.path.join(BASE_DIR, "audiobooks")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DEFAULT_BGM = os.path.join(ASSETS_DIR, "bgm_soft.mp3")  # optional
ALLOWED_EXTENSIONS = {"txt", "pdf", "docx", "doc"}

os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

# Optionally set an env var to use alternative TTS (ElevenLabs / OpenAI)
# e.g., os.environ["ELEV_API_KEY"] = "..."
USE_EXTERNAL_TTS = os.environ.get("USE_EXTERNAL_TTS", "false").lower() == "true"

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("echoverse")

# ---------- Flask app ----------
app = Flask(__name__, static_folder="static", static_url_path="/static")

def allowed_file(filename: str) -> bool:
    if "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# Optional hook: replace this function with a call to ElevenLabs/OpenAI for higher-quality TTS.
def generate_tts_gtts(text: str, lang: str = "en", slow: bool = False, out_path: str = None):
    """Use gTTS to create MP3 at out_path."""
    if not out_path:
        out_path = os.path.join(AUDIO_DIR, f"{uuid.uuid4().hex}.mp3")
    tts = gTTS(text=text, lang=lang, slow=slow)
    tts.save(out_path)
    return out_path

@app.route("/")
def index():
    # serve a minimal info or UI (if you placed static/index.html)
    try:
        return send_from_directory("static", "index.html")
    except Exception:
        return jsonify({"message": "EchoVerse backend running. Use /api endpoints."})

@app.route("/api/upload", methods=["POST"])
def upload_file():
    """
    Upload a file (pdf/docx/txt). Returns a temporary path and extracted text summary.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": f"Unsupported file type: {file.filename}"}), 400

    fname = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{fname}")
    file.save(save_path)

    try:
        raw_text = load_text_from_file(save_path, fname)
        clean = clean_text(raw_text)
        # return first 500 chars as preview
        preview = clean[:500] + ("..." if len(clean) > 500 else "")
        return jsonify({"message": "File uploaded", "preview": preview, "text_length": len(clean)}), 200
    except Exception as e:
        logger.exception("File processing error")
        return jsonify({"error": str(e)}), 500

@app.route("/api/generate", methods=["POST"])
def generate():
    """
    Request JSON:
    {
      "text": "<text here>" OR omit if you use uploaded file and pass "uploaded_file": "<filename>",
      "language": "en",
      "use_bgm": true,
      "summary": false,
      "title": "My Book"
    }
    """
    try:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()
        uploaded_file = data.get("uploaded_file")  # optional: path stored from /api/upload preview
        language = data.get("language", "en")
        use_bgm = bool(data.get("use_bgm", False))
        summary = bool(data.get("summary", False))
        title = data.get("title", "echoverse")

        # If an uploaded file id/name was provided, attempt to read from uploads dir
        if not text and uploaded_file:
            upload_path = os.path.join(UPLOAD_DIR, uploaded_file)
            if not os.path.exists(upload_path):
                return jsonify({"error": "Uploaded file not found on server"}), 404
            text = load_text_from_file(upload_path, uploaded_file)

        if not text:
            return jsonify({"error": "No text provided"}), 400

        # Optionally: basic summarization (naive) -- replace with transformer-based later
        if summary:
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
            text = " ".join(sentences[:6])

        # Split into smaller chunks for TTS
        chunks = split_into_chunks(text, max_chars=1800)
        logger.info("Split text into %d chunk(s)", len(chunks))

        # For each chunk, decide slow/fast based on sentiment
        temp_audio_paths = []
        for i, chunk in enumerate(chunks, start=1):
            mood = sentiment_mood(chunk)
            slow_flag = True if mood in ("negative", "neutral") else False
            # You can replace generate_tts_gtts with an external TTS function here
            temp_name = f"{uuid.uuid4().hex}_part{i}.mp3"
            temp_path = os.path.join(AUDIO_DIR, temp_name)
            generate_tts_gtts(chunk, lang=language, slow=slow_flag, out_path=temp_path)
            temp_audio_paths.append(temp_path)

        # Merge
        combined = merge_audio_files(temp_audio_paths)

        # Optionally mix background music
        if use_bgm and os.path.exists(DEFAULT_BGM):
            combined = mix_with_bgm(combined, DEFAULT_BGM, bgm_gain_db=-22.0)

        out_name = f"{safe_filename(title)}-{uuid.uuid4().hex[:8]}.mp3"
        out_path = os.path.join(AUDIO_DIR, out_name)
        # Export final mp3
        combined.export(out_path, format="mp3")

        # cleanup temp parts
        for p in temp_audio_paths:
            try:
                os.remove(p)
            except Exception:
                pass

        download_url = f"/api/download/{out_name}"
        return jsonify({"message": "success", "file": out_name, "download_url": download_url}), 200

    except Exception as e:
        logger.exception("Generation failed")
        return jsonify({"error": str(e)}), 500

@app.route("/api/download/<filename>", methods=["GET"])
def download(filename):
    file_path = os.path.join(AUDIO_DIR, filename)
    if not os.path.exists(file_path):
        return jsonify({"error": "File not found"}), 404
    return send_file(file_path, as_attachment=True)

# Simple health check
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    # Ensure ffmpeg is available for pydub (recommended).
    # On Windows: install ffmpeg and add to PATH. On Ubuntu: apt install ffmpeg
    app.run(debug=True, host="127.0.0.1", port=5000)
