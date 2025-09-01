from __future__ import annotations
import os
import uuid
import asyncio
import requests
import librosa
from pathlib import Path
from threading import Lock
from urllib.parse import urljoin

from fastapi import FastAPI, Request, BackgroundTasks, WebSocket
from fastapi.responses import Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from twilio.twiml.voice_response import VoiceResponse

from transcriber import model_whisper, transcription
from tts_service import CoquiTTSService
from llm_client import query_gemma3_ollama

from dotenv import load_dotenv
load_dotenv()

TWILIO_SID  = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")

GEN_DIR = "generated_audio"
os.makedirs(GEN_DIR, exist_ok=True)

# --- multi-turn config ---
MAX_TURNS = 6  # safety cap per call
TURN_COUNT: dict[str, int] = {}  # CallSid -> turns completed

# Concurrency gate for TTS
_tts_lock = Lock()

# Initialize TTS once
tts = CoquiTTSService(model_name="tts_models/en/ljspeech/fast_pitch", use_gpu=True)

app = FastAPI()

# Serve generated audio and static UI files
app.mount("/audio", StaticFiles(directory=GEN_DIR), name="audio")
app.mount("/static", StaticFiles(directory="static"), name="static")

# -----------------------------
# Real-time WebSocket broadcast
# -----------------------------
_active_connections: set[WebSocket] = set()
_ws_lock = Lock()

@app.websocket("/ws/live-call")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    with _ws_lock:
        _active_connections.add(ws)
    try:
        # Keep the connection alive; client doesn't need to send messages.
        while True:
            await ws.receive_text()
    except Exception:
        pass
    finally:
        with _ws_lock:
            _active_connections.discard(ws)

async def _broadcast_event(event: dict):
    """Send JSON event to all connected WebSocket clients; drop dead sockets silently."""
    dead: list[WebSocket] = []
    with _ws_lock:
        conns = list(_active_connections)
    for ws in conns:
        try:
            await ws.send_json(event)
        except Exception:
            dead.append(ws)
    if dead:
        with _ws_lock:
            for d in dead:
                _active_connections.discard(d)

def _absolute_url(request: Request, path_or_url: str) -> str:
    if path_or_url.startswith(("http://", "https://")):
        return path_or_url
    base = str(request.base_url)  # ends with /
    return urljoin(base, path_or_url.lstrip("/"))

@app.get("/health")
async def health():
    return JSONResponse({"status": "ok"})

@app.post("/twilio-voice")
async def twilio_voice(request: Request):
    """
    Start (or continue) a turn: immediately record -> /handle-recording.
    No repeated voice prompts; only an optional one-time greeting on first turn.
    """
    form = await request.form()
    sid = str(form.get("CallSid") or request.query_params.get("sid") or "")
    if not sid:
        sid = uuid.uuid4().hex

    # initialize turn counter if needed
    TURN_COUNT[sid] = TURN_COUNT.get(sid, 0)
    current_turn = TURN_COUNT[sid]

    vr = VoiceResponse()

    # Optional: one-time greeting on very first connect. Remove this block if you want absolute silence.
    if current_turn == 0:
        vr.say("You're connected. I'm listening.")
        vr.pause(length=0.5)

    # Immediately record caller speech; stop after 5s of silence, no beep, no extra prompts.
    action_url = _absolute_url(request, f"/handle-recording?sid={sid}")
    vr.record(
        action=action_url,
        method="POST",
        max_length=30,
        play_beep=False,   # no beep
        timeout=5,         # end when caller is silent for 5s
    )

    # If Twilio never gets audio (timeout), this runs once
    vr.say("I didn't receive a recording. Goodbye.")
    vr.hangup()
    return Response(str(vr), media_type="text/xml")


def _process_recording(recording_url: str, out_rel_path: str) -> None:
    """
    Download caller audio, run Whisper -> LLM -> TTS, save WAV to GEN_DIR/out_rel_path.
    Also save the original caller audio for web UI playback and broadcast events for the UI.
    """
    tmp_in = os.path.join(GEN_DIR, f"tmp_{uuid.uuid4().hex}.wav")

    try:
        # 1) download recording
        r = requests.get(recording_url, timeout=120, auth=(TWILIO_SID, TWILIO_TOKEN))
        r.raise_for_status()
        with open(tmp_in, "wb") as f:
            f.write(r.content)

        # 2) move caller audio to a permanent file under /audio
        caller_name = f"caller_{uuid.uuid4().hex}.wav"
        caller_abs = os.path.join(GEN_DIR, caller_name)
        os.replace(tmp_in, caller_abs)  # atomic move

        # 3) load audio at 16k mono for Whisper
        audio, _sr = librosa.load(caller_abs, sr=16000, mono=True)

        # 4) transcribe
        text = (transcription(audio, model_whisper) or "").strip()
        print(f"[Whisper] {text}")

        # Broadcast: caller audio + transcript
        asyncio.run(_broadcast_event({
            "type": "caller_audio",
            "file": f"/audio/{caller_name}",
            "transcript": text
        }))
        # Optional: also broadcast a text-only transcription event
        asyncio.run(_broadcast_event({
            "type": "transcription",
            "text": text
        }))

        # 5) LLM
        reply = (query_gemma3_ollama(text) or "Sorry, I couldn't generate a response.").strip()
        print(f"[LLM] {reply}")
        asyncio.run(_broadcast_event({
            "type": "llm_reply",
            "text": reply
        }))

        # 6) TTS -> WAV (telephony-safe; transcript.py writes 8kHz mono PCM16)
        out_abs_path = os.path.join(GEN_DIR, out_rel_path)
        with _tts_lock:
            tts.generate_speech(reply, out_abs_path)
        print(f"[TTS] saved to {out_abs_path}")

        # Broadcast: agent audio ready
        asyncio.run(_broadcast_event({
            "type": "agent_audio",
            "file": f"/audio/{out_rel_path}",
            "transcript": reply
        }))

    except Exception as e:
        print(f"[PROCESS] Error: {e}")
    finally:
        # Ensure temp file is gone if not moved
        try:
            if os.path.exists(tmp_in):
                os.remove(tmp_in)
        except Exception as e:
            print(f"[CLEANUP] Could not remove {tmp_in}: {e}")

@app.post("/handle-recording")
async def handle_recording(request: Request, background_tasks: BackgroundTasks):
    """
    Twilio posts here after <Record>.
    Kick off processing asynchronously, then redirect to a waiter that polls until the WAV exists.
    """
    form = await request.form()
    print("[/handle-recording] form:", dict(form))

    sid = request.query_params.get("sid") or str(form.get("CallSid") or "")
    if not sid:
        sid = uuid.uuid4().hex

    recording_url = str(form.get("RecordingUrl", ""))  # usually no extension
    if recording_url and not recording_url.endswith((".wav", ".mp3")):
        recording_url += ".wav"

    if not recording_url:
        vr = VoiceResponse()
        vr.say("I couldn't access your recording. Please try again.")
        vr.hangup()
        return Response(str(vr), media_type="text/xml")

    # Output WAV path under /audio (agent response file name)
    out_name = f"agent_{uuid.uuid4().hex}.wav"

    background_tasks.add_task(_process_recording, recording_url, out_name)

    # redirect to waiter loop, carrying sid
    vr = VoiceResponse()
    wait_url = _absolute_url(request, f"/wait-for-audio?sid={sid}&f={out_name}&tries=0")
    vr.redirect(wait_url, method="POST")
    return Response(str(vr), media_type="text/xml")

@app.post("/wait-for-audio")
async def wait_for_audio(request: Request):
    """
    If audio is ready, <Play> it and then loop back to /twilio-voice for the next turn.
    Otherwise, Pause+Redirect back here until ready or until we time out.
    """
    params = dict(request.query_params)
    sid = params.get("sid", "")
    fname = params.get("f", "")
    tries = int(params.get("tries", "0"))

    MAX_TRIES = 60  # ~120s at 2s per loop
    file_path = Path(GEN_DIR) / fname

    vr = VoiceResponse()

    if file_path.exists():
        # play the WAV (absolute URL)
        play_url = _absolute_url(request, f"/audio/{fname}")
        vr.play(play_url)

        # bump the turn count now that we completed a turn
        if sid:
            TURN_COUNT[sid] = TURN_COUNT.get(sid, 0) + 1

        # continue if we haven't hit MAX_TURNS; otherwise say bye
        turns_done = TURN_COUNT.get(sid, 0)
        if turns_done >= MAX_TURNS:
            vr.say("Thanks for calling. Goodbye.")
            vr.hangup()
            return Response(str(vr), media_type="text/xml")

        # loop back for next turn (stay in the same call)
        next_turn_url = _absolute_url(request, f"/twilio-voice?sid={sid}")
        vr.redirect(next_turn_url, method="POST")
        return Response(str(vr), media_type="text/xml")

    # Not ready yet
    if tries >= MAX_TRIES:
        vr.say("Sorry, I'm still preparing your answer. Please call again later.")
        vr.hangup()
        return Response(str(vr), media_type="text/xml")

    vr.pause(length=2)
    next_url = _absolute_url(request, f"/wait-for-audio?sid={sid}&f={fname}&tries={tries+1}")
    vr.redirect(next_url, method="POST")
    return Response(str(vr), media_type="text/xml")
