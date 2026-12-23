"""Wav2Vec 2.0 embeddings as short sequences, cached on disk."""
import zlib

import librosa
import numpy as np
import torch
from transformers import Wav2Vec2Model

SAMPLE_RATE = 16_000
MODEL_NAME = "facebook/wav2vec2-base-960h"
CHUNK_S = 20  # audio is embedded in chunks so that it fits on a 2 GB GPU
FRAMES_PER_STEP = 10  # Wav2Vec gives about 50 frames/s; averaging 10 gives about 5 steps/s


def augment(audio, rng):
    """Random noise, time stretch, pitch shift and shift, each with probability 0.5."""
    if rng.random() < 0.5:
        audio = audio + rng.uniform(0.001, 0.015) * rng.standard_normal(len(audio))
    if rng.random() < 0.5:
        audio = librosa.effects.time_stretch(audio, rate=rng.uniform(0.8, 1.25))
    if rng.random() < 0.5:
        audio = librosa.effects.pitch_shift(audio, sr=SAMPLE_RATE, n_steps=rng.uniform(-2, 2))
    if rng.random() < 0.5:
        audio = np.roll(audio, int(rng.uniform(-0.1, 0.1) * len(audio)))
    return audio.astype(np.float32)


def pool_frames(frames, size=FRAMES_PER_STEP):
    """Average consecutive groups of frames: (T, d) -> (ceil(T / size), d)."""
    return np.stack([frames[i:i + size].mean(0) for i in range(0, len(frames), size)])


class Embedder:
    def __init__(self, cache_dir, device):
        self.cache_dir, self.device, self.model = cache_dir, device, None
        cache_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, path, variant=0):
        """Sequence (steps, 768) for a recording. variant 0 is the original, 1.. are augmented."""
        cached = self.cache_dir / f"{path.stem}.{variant}.npy"
        if not cached.exists():
            audio, _ = librosa.load(path, sr=SAMPLE_RATE)
            if variant:
                audio = augment(audio, np.random.default_rng([variant, zlib.crc32(path.stem.encode())]))
            np.save(cached, self._embed(audio).astype(np.float16))
        return np.load(cached).astype(np.float32)

    @torch.no_grad()
    def _embed(self, audio):
        if self.model is None:
            self.model = Wav2Vec2Model.from_pretrained(MODEL_NAME).to(self.device).eval()
        audio = (audio - audio.mean()) / (audio.std() + 1e-7)
        size = CHUNK_S * SAMPLE_RATE
        chunks = [audio[i:i + size] for i in range(0, len(audio), size)]
        chunks = [c for c in chunks if len(c) >= SAMPLE_RATE] or [np.pad(audio, (0, SAMPLE_RATE))]
        frames = [self.model(torch.from_numpy(c)[None].to(self.device)).last_hidden_state[0].cpu().numpy()
                  for c in chunks]
        return pool_frames(np.concatenate(frames))
