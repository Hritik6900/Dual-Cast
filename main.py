"""
Valorant Commentary Stream — WebSocket + MSE
Fixes applied:
  1. /index.html 404 fixed — both / and /index.html routes served
  2. ElevenLabs replaces Coqui (no sentence splitting, better quality)
  3. Broadcast lock released BEFORE send — dead client can't block others
  4. buffer_chunk uses monotonic clock — accurate frame pacing
  5. Single FFmpeg mux pass — no 3-pass chain that silently fails
"""

import asyncio, base64, io, os, subprocess, threading, time, wave
import cv2, numpy as np, requests, torch, uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────
TEST_MODE        = True
TEST_VIDEO_PATH  = "output_fixed.mp4"
OLLAMA_URL       = "http://127.0.0.1:11434/api/generate"
MODEL_NAME       = "qwen2.5vl:7b"
CHUNK_SECONDS    = 5
VLM_FRAMES       = 5
VIDEO_FPS        = 30
OUT_W, OUT_H     = 640, 360
TTS_SR           = 44100   # ElevenLabs default output sample rate

ELEVENLABS_KEY   = "sk_bbfe795f193ffaffbe430dbe1309b14b691027f22031cff9"
ELEVENLABS_VOICE = "KZQ3eUXICzZigFmENirA"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Globals ───────────────────────────────────────────────────────────────────
_frame            = None
_frame_lock       = threading.Lock()
_clients: set     = set()
_clients_lock     = None        # asyncio.Lock — created in lifespan
latest_commentary = ""
history: list[str] = []

# ── Frame reader (background thread) ─────────────────────────────────────────
def frame_reader():
    global _frame
    src = TEST_VIDEO_PATH if TEST_MODE else "rtmp://YOUR_RTMP_URL/live/obs"
    while True:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            time.sleep(2); continue
        while True:
            ok, f = cap.read()
            if not ok:
                if TEST_MODE:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                break
            with _frame_lock:
                _frame = f
            if TEST_MODE:
                time.sleep(1 / VIDEO_FPS)
        cap.release()
        time.sleep(1)

# ── Buffer chunk (runs in executor) ──────────────────────────────────────────
def buffer_chunk() -> list:
    total  = int(CHUNK_SECONDS * VIDEO_FPS)
    frames = []
    start  = time.monotonic()
    for i in range(total):
        deadline = start + (i + 1) / VIDEO_FPS
        gap = deadline - time.monotonic()
        if gap > 0:
            time.sleep(gap)
        with _frame_lock:
            if _frame is not None:
                frames.append(_frame.copy())
    return frames

# ── VLM ───────────────────────────────────────────────────────────────────────
_vlm_n = 0

def query_vlm(frames: list) -> str:
    global _vlm_n
    _vlm_n += 1
    idxs = [int(i * (len(frames) - 1) / (VLM_FRAMES - 1)) for i in range(VLM_FRAMES)]
    imgs = []
    for i in idxs:
        f = frames[i]
        h, w = f.shape[:2]
        small = cv2.resize(f, (640, int(h * 640 / w)))
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).save(buf, "JPEG", quality=70)
        imgs.append(base64.b64encode(buf.getvalue()).decode())

    hist_txt = ""
    if history:
        hist_txt = "Already said:\n" + "\n".join(f"  {l}" for l in history[-4:])
        hist_txt += "\nSay something completely different.\n\n"

    prompt = (
        "You are a Valorant esports caster. "
        f"{hist_txt}"
        "ONE sentence only, max 15 words, present tense, no filler words.\n"
        "Cast line:"
    )
    try:
        r = requests.post(OLLAMA_URL, json={
            "model":   MODEL_NAME,
            "prompt":  prompt,
            "images":  imgs,
            "stream":  False,
            "options": {"num_predict": 40, "temperature": 0.8, "seed": _vlm_n},
        }, timeout=60)
        text = r.json().get("response", "").strip().strip('"').strip("'")
        for prefix in ("Cast line:", "cast line:"):
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].strip()
        return text
    except Exception as e:
        print(f"[VLM] error: {e}")
        return ""

# ── ElevenLabs TTS → float32 PCM ─────────────────────────────────────────────
def synthesize(text: str) -> np.ndarray:
    """
    Calls ElevenLabs API → MP3 bytes → decoded to float32 PCM via ffmpeg.
    Returns 1s of silence on any failure so the pipeline never crashes.
    """
    print(f"[TTS] '{text[:70]}'")
    silence = np.zeros(TTS_SR, dtype=np.float32)
    try:
        r = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE}",
            headers={
                "xi-api-key":   ELEVENLABS_KEY,
                "Content-Type": "application/json",
                "Accept":       "audio/mpeg",
            },
            json={
                "text":     text,
                "model_id": "eleven_monolingual_v1",
                "voice_settings": {"stability": 0.4, "similarity_boost": 0.8},
            },
            timeout=30,
        )
        r.raise_for_status()

        # Decode MP3 → raw float32 PCM using ffmpeg
        proc = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "mp3", "-i", "pipe:0",
             "-f", "f32le", "-ar", str(TTS_SR), "-ac", "1", "pipe:1"],
            input=r.content, capture_output=True,
        )
        if proc.returncode != 0 or not proc.stdout:
            print(f"[TTS] decode failed: {proc.stderr.decode()[:200]}")
            return silence

        audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        print(f"[TTS] {len(audio)/TTS_SR:.1f}s audio")
        return audio

    except Exception as e:
        print(f"[TTS] error: {e}")
        return silence

# ── Mux frames + audio → WebM (single FFmpeg pass) ───────────────────────────
def mux(frames: list, audio: np.ndarray, idx: int) -> bytes:
    dur      = len(audio) / TTS_SR
    n_frames = max(int(dur * VIDEO_FPS), len(frames))
    padded   = frames + [frames[-1]] * (n_frames - len(frames))
    raw_vid  = b"".join(cv2.resize(f, (OUT_W, OUT_H)).tobytes() for f in padded)

    tmp_wav = f"/tmp/vc_{idx}.wav"
    tmp_out = f"/tmp/vc_{idx}.webm"
    try:
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        with wave.open(tmp_wav, "w") as wf:
            wf.setnchannels(1); wf.setsampwidth(2)
            wf.setframerate(TTS_SR); wf.writeframes(pcm.tobytes())

        proc = subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            # video: raw BGR from stdin
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(VIDEO_FPS),
            "-i", "pipe:0",
            # audio: WAV file
            "-i", tmp_wav,
            # video codec
            "-c:v", "libvpx", "-b:v", "900k",
            "-deadline", "realtime", "-cpu-used", "8", "-auto-alt-ref", "0",
            "-g", str(VIDEO_FPS),
            # audio codec
            "-c:a", "libopus", "-b:a", "96k", "-ar", "48000",
            # output
            "-f", "webm", "-cluster_time_limit", "999",
            tmp_out,
        ], input=raw_vid, capture_output=True)

        if proc.returncode != 0:
            print(f"[MUX] ffmpeg error:\n{proc.stderr.decode()[:300]}")
            return b""

        data = open(tmp_out, "rb").read()
        print(f"[MUX] chunk {idx} → {len(data)//1024}KB ({dur:.1f}s)")
        return data

    except Exception as e:
        print(f"[MUX] exception: {e}")
        return b""
    finally:
        for f in (tmp_wav, tmp_out):
            try: os.remove(f)
            except: pass

# ── Broadcast — lock released BEFORE send ────────────────────────────────────
async def broadcast(data: bytes):
    async with _clients_lock:
        clients = set(_clients)          # snapshot, release lock immediately
    dead = set()
    for ws in clients:
        try:
            await asyncio.wait_for(ws.send_bytes(data), timeout=5)
        except:
            dead.add(ws)
    if dead:
        async with _clients_lock:
            _clients.difference_update(dead)
        print(f"[WS] dropped {len(dead)} dead client(s)")

# ── Pipeline ──────────────────────────────────────────────────────────────────
FALLBACKS = [
    "Both teams repositioning — pressure building.",
    "Economy round — every pick matters.",
    "Tight rotations happening across the map.",
    "One mistake ends this round.",
]

async def pipeline():
    global latest_commentary
    loop = asyncio.get_running_loop()

    print("[PIPELINE] waiting for first frame...")
    while True:
        with _frame_lock:
            if _frame is not None: break
        await asyncio.sleep(0.5)
    print("[PIPELINE] first frame — starting.")

    idx = 0
    while True:
        frames = await loop.run_in_executor(None, buffer_chunk)
        if not frames:
            await asyncio.sleep(1); continue

        text = await loop.run_in_executor(None, query_vlm, frames)
        if not text:
            text = FALLBACKS[idx % len(FALLBACKS)]

        latest_commentary = text
        history.append(text)
        if len(history) > 6:
            history.pop(0)
        print(f"[{idx}] {text}")

        audio = await loop.run_in_executor(None, synthesize, text)
        webm  = await loop.run_in_executor(None, mux, frames, audio, idx)
        if webm:
            await broadcast(webm)
        idx += 1

async def pipeline_watchdog():
    while True:
        try:
            await pipeline()
        except Exception as e:
            import traceback; traceback.print_exc()
            await asyncio.sleep(3)

# ── FastAPI ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _clients_lock
    _clients_lock = asyncio.Lock()
    threading.Thread(target=frame_reader, daemon=True).start()
    task = asyncio.create_task(pipeline_watchdog())
    yield
    task.cancel()

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    async with _clients_lock:
        _clients.add(ws)
    print(f"[WS] +1 client ({len(_clients)} total)")
    try:
        while True:
            await asyncio.sleep(30)
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    finally:
        async with _clients_lock:
            _clients.discard(ws)
        print(f"[WS] -1 client ({len(_clients)} total)")

@app.get("/commentary")
async def get_commentary():
    return {"text": latest_commentary}

# Fix: both routes serve the same file
@app.get("/")
@app.get("/index.html")
async def index():
    return HTMLResponse(open("index.html").read())

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")