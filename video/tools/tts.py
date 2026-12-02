"""ElevenLabs TTS with timestamps. Usage: tts.py VOICE_ID OUT_STEM "text" [model] [speed]"""
import base64, json, os, sys, urllib.request

key = os.environ["ELEVENLABS_API_KEY"]
voice, stem, text = sys.argv[1:4]
model = sys.argv[4] if len(sys.argv) > 4 else "eleven_v4"
speed = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
body = {"text": text, "model_id": model,
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.8, "style": 0.15, "speed": speed}}
req = urllib.request.Request(
    f"https://api.elevenlabs.io/v1/text-to-speech/{voice}/with-timestamps?output_format=mp3_44100_192",
    data=json.dumps(body).encode(), headers={"xi-api-key": key, "Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r:
    d = json.load(r)
open(stem + ".mp3", "wb").write(base64.b64decode(d["audio_base64"]))
json.dump(d.get("normalized_alignment") or d.get("alignment"), open(stem + ".json", "w"))
print(stem, "ok")
