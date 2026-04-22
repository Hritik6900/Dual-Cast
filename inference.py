import cv2
import requests
import base64
import time
import logging

# ================= CONFIG =================
TEST = True                      # True → input.mp4, False → RTSP
VIDEO_PATH = "input.mp4"
RTSP_URL = "rtsp://your_stream_url"

MODEL = "qwen2.5vl:32b"          # or qwen2.5vl:32b-q4_K_M
OLLAMA_URL = "http://localhost:11434/api/generate"

FRAME_SKIP = 30                  # process every N frames
TIMEOUT = 60                    # API timeout
RESIZE = (640, 360)             # reduce load

# ==========================================


# ================= LOGGING =================
logging.basicConfig(
    filename="commentary.logs",
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)
# ===========================================


# ================= PROMPT ==================
SYSTEM_PROMPT = """
You are an AI esports commentary agent for the game Valorant.

STRICT RULES:
- Only describe what is clearly visible in the frame.
- Do NOT guess, assume, or hallucinate.
- Do NOT mention anything not visible.
- Keep commentary SHORT (1–2 sentences max).
- Use a professional esports casting tone.

Focus on:
- Player actions (shooting, moving, aiming)
- Combat events (kills, fights, engagements)
- Objectives (spike planted, defusing)
- Game state (round win/loss if visible)

If nothing important is happening, say:
"No significant action."

Do NOT repeat the same sentence again and again.
Avoid filler phrases like "It looks like" or "Maybe".

Output ONLY the commentary.
"""
# ===========================================


# ================= HELPERS ==================
def encode_frame(frame):
    _, buffer = cv2.imencode(".jpg", frame)
    return base64.b64encode(buffer).decode("utf-8")


history = []


def build_prompt():
    recent = "\n".join(history[-3:])  # last 3 lines memory
    return f"{SYSTEM_PROMPT}\n\nRecent commentary:\n{recent}\n\nNow describe the current frame:"


def query_ollama(image_b64, prompt):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT)
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except Exception as e:
        return f"[ERROR] {str(e)}"


def get_source():
    return VIDEO_PATH if TEST else RTSP_URL
# ===========================================


# ================= MAIN =====================
def main():
    source = get_source()
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("❌ Failed to open video/stream")
        return

    print("🚀 Starting Valorant Commentary Agent...\n")

    frame_id = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("⚠️ Stream ended or failed")
            break

        if frame_id % FRAME_SKIP == 0:
            start = time.time()

            # resize for performance
            frame_resized = cv2.resize(frame, RESIZE)

            img_b64 = encode_frame(frame_resized)
            prompt = build_prompt()

            result = query_ollama(img_b64, prompt)

            # update memory
            history.append(result)
            if len(history) > 10:
                history.pop(0)

            latency = time.time() - start

            # console output
            print(f"🎬 Frame {frame_id}")
            print(f"🧠 {result}")
            print(f"⏱ {latency:.2f}s\n")

            # logging
            logging.info(f"Frame {frame_id} | {result}")

        frame_id += 1

    cap.release()
    print("✅ Done")


if __name__ == "__main__":
    main()