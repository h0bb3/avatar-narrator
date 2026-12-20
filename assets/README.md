# Assets

Place your personal inputs here (keep private recordings out of git — `assets/voices/` is gitignored):

- `assets/portrait.png` — your source portrait (works best with a clean, slightly stylized or painted headshot facing the camera with warm even lighting).
- `assets/voices/voice.wav` — a clean 30–60 second 24 kHz mono English reference clip prepared with:

```bash
.venv/bin/python scripts/prepare_voice.py recording.m4a assets/voices/voice.wav
```
