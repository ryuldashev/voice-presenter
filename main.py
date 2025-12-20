import os
import json
import base64
import asyncio
from typing import Set
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from dotenv import load_dotenv
import httpx
from openai import OpenAI

load_dotenv()

app = FastAPI(title="Voice Presenter")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# API clients
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID")

# Connected display clients
display_clients: Set[WebSocket] = set()


async def transcribe_audio(audio_data: bytes) -> str:
    """Transcribe audio using OpenAI Whisper API."""
    try:
        # Create a temporary file-like object
        response = openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=("audio.webm", audio_data, "audio/webm"),
            language="ru"
        )
        return response.text
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""


async def translate_text(text: str) -> dict:
    """Translate Russian text to Uzbek and English using GPT-4."""
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": """You are a professional translator. Translate the given Russian text to Uzbek and English.

Return JSON in this exact format:
{
    "uzbek": "translation in Uzbek",
    "english": "translation in English"
}

Important:
- Keep the same tone and style
- Translate naturally, not word-by-word
- For Uzbek, use Latin script (not Cyrillic)"""
                },
                {
                    "role": "user",
                    "content": text
                }
            ],
            response_format={"type": "json_object"}
        )
        result = json.loads(response.choices[0].message.content)
        return result
    except Exception as e:
        print(f"Translation error: {e}")
        return {"uzbek": "", "english": ""}


async def synthesize_speech(text: str) -> bytes:
    """Synthesize speech using ElevenLabs API."""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}",
                headers={
                    "xi-api-key": ELEVENLABS_API_KEY,
                    "Content-Type": "application/json"
                },
                json={
                    "text": text,
                    "model_id": "eleven_multilingual_v2",
                    "voice_settings": {
                        "stability": 0.5,
                        "similarity_boost": 0.75
                    }
                },
                timeout=30.0
            )
            if response.status_code == 200:
                return response.content
            else:
                print(f"ElevenLabs error: {response.status_code} - {response.text}")
                return b""
    except Exception as e:
        print(f"Speech synthesis error: {e}")
        return b""


async def broadcast_to_displays(message: dict):
    """Send message to all connected display clients."""
    disconnected = set()
    for client in display_clients:
        try:
            await client.send_json(message)
        except:
            disconnected.add(client)
    display_clients.difference_update(disconnected)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})


@app.get("/speaker", response_class=HTMLResponse)
async def speaker_page(request: Request):
    return templates.TemplateResponse("speaker.html", {"request": request})


@app.get("/display", response_class=HTMLResponse)
async def display_page(request: Request):
    return templates.TemplateResponse("display.html", {"request": request})


@app.websocket("/ws/speaker")
async def speaker_websocket(websocket: WebSocket):
    """WebSocket endpoint for speaker (receives audio, processes it)."""
    await websocket.accept()
    print("Speaker connected")

    try:
        while True:
            # Receive audio data as base64
            data = await websocket.receive_json()

            if data.get("type") == "audio":
                audio_base64 = data.get("audio", "")
                audio_bytes = base64.b64decode(audio_base64)

                # Send processing status
                await broadcast_to_displays({"type": "processing", "status": "transcribing"})

                # 1. Transcribe audio
                russian_text = await transcribe_audio(audio_bytes)
                if not russian_text:
                    continue

                print(f"Transcribed: {russian_text}")

                # Send Russian text immediately
                await broadcast_to_displays({
                    "type": "text",
                    "russian": russian_text,
                    "uzbek": "...",
                    "english": "..."
                })

                # 2. Translate text
                await broadcast_to_displays({"type": "processing", "status": "translating"})
                translations = await translate_text(russian_text)

                print(f"Translated: {translations}")

                # Send translations
                await broadcast_to_displays({
                    "type": "text",
                    "russian": russian_text,
                    "uzbek": translations.get("uzbek", ""),
                    "english": translations.get("english", "")
                })

                # 3. Synthesize speech (Uzbek)
                await broadcast_to_displays({"type": "processing", "status": "synthesizing"})
                uzbek_text = translations.get("uzbek", "")
                if uzbek_text:
                    audio = await synthesize_speech(uzbek_text)
                    if audio:
                        audio_base64 = base64.b64encode(audio).decode()
                        await broadcast_to_displays({
                            "type": "audio",
                            "audio": audio_base64
                        })

                await broadcast_to_displays({"type": "processing", "status": "done"})

    except WebSocketDisconnect:
        print("Speaker disconnected")


@app.websocket("/ws/display")
async def display_websocket(websocket: WebSocket):
    """WebSocket endpoint for display screens."""
    await websocket.accept()
    display_clients.add(websocket)
    print(f"Display connected. Total displays: {len(display_clients)}")

    try:
        while True:
            # Keep connection alive, receive any commands
            await websocket.receive_text()
    except WebSocketDisconnect:
        display_clients.discard(websocket)
        print(f"Display disconnected. Total displays: {len(display_clients)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
