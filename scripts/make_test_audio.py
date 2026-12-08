"""Generate a synthetic 'retailer' audio track (Sarvam TTS, different voice) with pauses, for voice smoke tests."""
import base64, io, json, sys, wave
import numpy as np, requests
from gtagent import config

LINES = [  # (silence_before_s, text)
    (7.0, "हाँ जी, Gupta Stores ही है, बोलिए।"),
    (9.0, "Saffola Gold 5 litre वाले 4 भेज दो, और Nihar 500 ml के 10 piece।"),
    (11.0, "बस इतना ही, और कुछ नहीं चाहिए।"),
    (12.0, "हाँ, confirm कर दो।"),
    (10.0, ""),
]
SR = 16000

def tts(text):
    r = requests.post("https://api.sarvam.ai/text-to-speech", headers={"api-subscription-key": config.SARVAM_API_KEY},
                      json={"text": text, "target_language_code": "hi-IN", "model": "bulbul:v3", "speaker": "ratan",
                            "speech_sample_rate": SR}, timeout=30)
    r.raise_for_status()
    wav = wave.open(io.BytesIO(base64.b64decode(r.json()["audios"][0])))
    return np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)

chunks = []
for pause, text in LINES:
    chunks.append(np.zeros(int(pause * SR), dtype=np.int16))
    if text:
        chunks.append(tts(text))
out = np.concatenate(chunks)
path = sys.argv[1] if len(sys.argv) > 1 else "tests/audio/retailer_R027.wav"
with wave.open(path, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(out.tobytes())
print(path, round(len(out) / SR, 1), "s")
