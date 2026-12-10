"""Part A - local, verbatim speech-to-text with faster-whisper.

Why faster-whisper?
* Runs fully on-device (CPU or Apple Silicon / CUDA): PHI never leaves the machine.
* CTranslate2 int8 inference is ~4x faster than the reference openai-whisper
  implementation at the same accuracy, so a 14-minute dictation is practical on a laptop.
* Same Whisper weights, so we can trade speed for accuracy by model size
  (`small.en` -> `medium.en` -> `large-v3`).

Accuracy levers for medical terminology
* English-only checkpoints (`*.en`) are more accurate for English dictation.
* `initial_prompt` primes the decoder with clinical vocabulary and dictation style
  (abbreviations, drug names, units), which measurably reduces misspelt terms.
* Beam search (beam_size=5) and temperature fallback for hard segments.
* Silero VAD removes long pauses, which otherwise trigger Whisper hallucinations.
* Every segment keeps its average log-probability so low-confidence spans can be
  flagged for human review instead of being silently trusted.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .audio import duration_seconds, load_audio

# Clinical priming text: a short description of the *style* and *vocabulary*, never
# example sentences. Lesson learnt on the sample file: a long prompt full of example
# vitals made Whisper skip the first 30 s of speech (the decoder "continued" the prompt
# instead of listening), so the prompt is kept to one neutral sentence of terms.
MEDICAL_PROMPT = (
    "Clinical encounter between a physician and a patient: history, review of systems, "
    "physical examination, assessment and plan; medical terminology, medication names and doses."
)

@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float

    @property
    def words_per_second(self) -> float:
        return len(self.text.split()) / max(self.end - self.start, 0.01)

    @property
    def low_confidence(self) -> bool:
        """Low decoder confidence, or a long span with very few words (likely dropped speech)."""
        sparse = (self.end - self.start) > 10 and self.words_per_second < 0.5
        return self.avg_logprob < -0.6 or sparse


@dataclass
class Transcript:
    model: str
    audio_seconds: float
    processing_seconds: float
    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()

    def low_confidence_segments(self) -> list[Segment]:
        return [s for s in self.segments if s.low_confidence]

    # ---- persistence ---------------------------------------------------
    def save(self, out_dir: str | Path, stem: str = "transcript") -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        txt = out / f"{stem}.txt"
        seg = out / f"{stem}_segments.json"
        txt.write_text(self.text + "\n", encoding="utf-8")
        payload = asdict(self)
        payload["low_confidence_count"] = len(self.low_confidence_segments())
        seg.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"text": txt, "segments": seg}

    @classmethod
    def load(cls, segments_json: str | Path) -> "Transcript":
        data = json.loads(Path(segments_json).read_text(encoding="utf-8"))
        segs = [Segment(**s) for s in data["segments"]]
        return cls(data["model"], data["audio_seconds"], data["processing_seconds"], segs)


def transcribe(
    audio_path: str | Path,
    model_size: str = "medium.en",
    device: str = "auto",
    compute_type: str = "int8",
    beam_size: int = 5,
    initial_prompt: str | None = MEDICAL_PROMPT,
) -> Transcript:
    """Transcribe `audio_path` verbatim with a local Whisper model."""
    from faster_whisper import WhisperModel  # imported lazily: heavy dependency

    t0 = time.time()
    audio = load_audio(audio_path)
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _info = model.transcribe(
        audio,
        language="en",
        beam_size=beam_size,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 700},
        initial_prompt=initial_prompt,
        condition_on_previous_text=True,
        temperature=[0.0, 0.2, 0.4],
    )
    segs = [
        Segment(
            start=round(s.start, 2),
            end=round(s.end, 2),
            text=s.text.strip(),
            avg_logprob=round(s.avg_logprob, 3),
            no_speech_prob=round(s.no_speech_prob, 3),
        )
        for s in segments  # generator: decoding happens here
    ]
    del model, segments
    gc.collect()
    return Transcript(
        model=model_size,
        audio_seconds=round(duration_seconds(audio), 2),
        processing_seconds=round(time.time() - t0, 1),
        segments=segs,
    )


def transcribe_isolated(audio_path: str | Path, **kwargs) -> Transcript:
    """Run `transcribe` in a short-lived child process.

    The native Whisper runtime does not hand its memory back to the OS when the model
    is deleted, so loading the 7B LLM afterwards in the same process can run out of
    memory on smaller machines (it was OOM-killed on a 7 GB box during testing).
    A child process returns all of that memory when it exits.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        return pool.submit(transcribe, str(audio_path), **kwargs).result()
