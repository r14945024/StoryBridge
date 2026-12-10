"""Sound events of the film's own sound (a knock, a phone ringing, a dog, applause), for the story pass.

Tutorial (sections 5.4, 6.2): what the sound already tells a blind viewer need not be described ("someone knocks"
when the knock is heard); the story pass sees these tags beside the dialogue and marks such lines redundant.

AudioSet tagger: the Audio Spectrogram Transformer fine-tuned on AudioSet (527 labels), on the CPU through
transformers (installed with optimum-intel). Its weights (~350 MB) are fetched from Hugging Face once. Anything
missing: Tagger() raises, and the caller turns sound events off with a note.
"""
import os
import re

import numpy as np

SR = 16000
MODEL = os.environ.get("STORYBRIDGE_SOUND_MODEL", "MIT/ast-finetuned-audioset-10-10-0.4593")
WIN, HOP = 3.0, 3.0      # seconds tagged at a time
MIN_P = 0.30             # a label kept at or above this probability
# only events a story can turn on, that a listener recognises; never speech or music (the dialogue is known)
STORY = re.compile(
    r"\bknock|\bdoor|doorbell|ding-dong|\bslam|telephone|ringtone|\bring\b|alarm|siren|bell|gunshot|gunfire|explosion|"
    r"firework|firecracker|glass|shatter|crash|smash|breaking|thunder|rain\b|applause|clapping|cheering|"
    r"laughter|crying|sobbing|baby cry|scream|shout|yell|cough|sneeze|footsteps|run\b|dog|bark|cat\b|meow|rooster|"
    r"chicken|bird|car horn|vehicle horn|honk|engine|motorcycle|car\b|truck|bus\b|train|helicopter|airplane|"
    r"whistle|\bdrum\b|gong|splash|typing|keys jangling|\bclock\b|tick-tock", re.I)
NOT = re.compile(r"throat|speech|music|singing|song|narration|conversation|silence|inside|outside|noise|hum|"
                 r"rumble|white noise|pink noise|static|environmental|room|reverberation", re.I)


class Tagger:
    def __init__(self, threads=4):
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        torch.set_num_threads(threads)
        self.torch = torch
        self.fe = ASTFeatureExtractor.from_pretrained(MODEL)
        self.model = ASTForAudioClassification.from_pretrained(MODEL).eval()
        self.labels = self.model.config.id2label

    def __call__(self, audio, start, end):
        """[(time, label, probability)] for the story-relevant events heard in [start, end) of a 16 kHz track."""
        clips, times = [], []
        t = start
        while t < end:
            x = audio[int(t * SR):int(min(end, t + WIN) * SR)]
            if len(x) >= SR and float(np.abs(x).max()) > 1e-3:   # a second at least, not silent
                clips.append(x.astype(np.float32)); times.append(t)
            t += HOP
        out = []
        for i in range(0, len(clips), 8):
            feats = self.fe(clips[i:i + 8], sampling_rate=SR, return_tensors="pt")
            with self.torch.no_grad():
                p = self.torch.sigmoid(self.model(**feats).logits).numpy()
            for t0, row in zip(times[i:i + 8], p):
                for k in np.argsort(-row)[:5]:
                    lab = self.labels[int(k)]
                    if row[k] >= MIN_P and STORY.search(lab) and not NOT.search(lab):
                        out.append((round(t0, 1), lab, round(float(row[k]), 2)))
        return out
