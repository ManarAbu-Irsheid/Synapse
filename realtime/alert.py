"""Audible alarm. No sound file needed: a siren is generated in memory.

Backends, tried in order: pygame (any OS) -> winsound (Windows) -> terminal bell.
Put a .wav path in Config.alarm_wav to use your own sound.
"""
import io
import time
import wave
from pathlib import Path

import numpy as np

RATE = 22050


def _siren_wav_bytes():
    """0.8 s siren alternating 900 Hz / 650 Hz, 16-bit mono WAV."""
    parts = []
    for freq in (900, 650):
        t = np.arange(int(RATE * 0.4)) / RATE
        parts.append(0.6 * np.sin(2 * np.pi * freq * t))
    pcm = (np.concatenate(parts) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class Alarm:
    def __init__(self, enabled=True, wav_path=""):
        self.enabled = enabled
        self.playing = False
        self._backend = None
        self._last_bell = 0.0
        if not enabled:
            return
        if wav_path and Path(wav_path).exists():
            self._wav = Path(wav_path).read_bytes()
        else:
            self._wav = _siren_wav_bytes()
        try:
            import pygame
            pygame.mixer.init()
            self._pg = pygame
            self._sound = pygame.mixer.Sound(file=io.BytesIO(self._wav))
            self._backend = "pygame"
        except Exception:
            try:
                import winsound
                self._ws = winsound
                self._backend = "winsound"
            except ImportError:
                self._backend = "bell"
        print(f"[info] alarm backend: {self._backend}")

    def start(self):
        if not self.enabled:
            return
        if self._backend == "bell":                 # terminal bell, at most once per second
            if time.time() - self._last_bell > 1.0:
                print("\a", end="", flush=True)
                self._last_bell = time.time()
            self.playing = True
            return
        if self.playing:
            return
        if self._backend == "pygame":
            self._sound.play(loops=-1)
        elif self._backend == "winsound":
            self._ws.PlaySound(self._wav, self._ws.SND_MEMORY | self._ws.SND_ASYNC | self._ws.SND_LOOP)
        self.playing = True

    def stop(self):
        if not self.playing:
            return
        if self._backend == "pygame":
            self._sound.stop()
        elif self._backend == "winsound":
            self._ws.PlaySound(None, self._ws.SND_PURGE)
        self.playing = False

    def close(self):
        self.stop()
        if self._backend == "pygame":
            self._pg.mixer.quit()
