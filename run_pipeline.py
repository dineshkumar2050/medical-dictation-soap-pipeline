"""Command-line entry point: audio -> transcript -> SOAP note (+ validation).

Examples
--------
    python run_pipeline.py --audio data/sample_dictation.mp3
    python run_pipeline.py --audio data/sample_dictation.mp3 --backend ollama --ollama-model llama3.1:8b
    python run_pipeline.py --skip-asr          # reuse outputs/transcript_segments.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from soap_pipeline.render import to_markdown
from soap_pipeline.soap import LLMConfig, generate_soap, save_json
from soap_pipeline.transcribe import Transcript, transcribe_isolated
from soap_pipeline.validate import validate_soap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default="data/sample_dictation.mp3")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--whisper-model", default="medium.en", help="tiny.en/base.en/small.en/medium.en/large-v3")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--skip-asr", action="store_true", help="reuse an existing transcript")
    ap.add_argument("--backend", default="llamacpp", choices=["llamacpp", "ollama"])
    ap.add_argument("--hf-repo", default=LLMConfig.hf_repo)
    ap.add_argument("--hf-file", default=LLMConfig.hf_file)
    ap.add_argument("--ollama-model", default=LLMConfig.ollama_model)
    args = ap.parse_args()

    out = Path(args.out)

    # Part A - speech to text
    seg_file = out / "transcript_segments.json"
    if args.skip_asr and seg_file.exists():
        transcript = Transcript.load(seg_file)
        print(f"[A] loaded transcript from {seg_file}")
    else:
        print(f"[A] transcribing {args.audio} with faster-whisper {args.whisper_model} ...")
        transcript = transcribe_isolated(args.audio, model_size=args.whisper_model, device=args.device)
        transcript.save(out)
        print(f"[A] {transcript.audio_seconds:.0f}s audio in {transcript.processing_seconds:.0f}s, "
              f"{len(transcript.low_confidence_segments())} low-confidence segments")

    # Part B - text to SOAP
    cfg = LLMConfig(backend=args.backend, hf_repo=args.hf_repo, hf_file=args.hf_file,
                    ollama_model=args.ollama_model)
    print(f"[B] generating SOAP note with {args.backend} ...")
    raw_soap = generate_soap(transcript.text, cfg)
    save_json(raw_soap, out / "soap_note_raw_llm.json")

    # Bonus - logic checks
    soap, report = validate_soap(raw_soap, transcript.text)
    save_json(soap, out / "soap_note.json")
    save_json(report.to_dict(), out / "validation_report.json")
    (out / "soap_note.md").write_text(to_markdown(soap, report.to_dict()), encoding="utf-8")

    print(f"[B] done: {out / 'soap_note.md'}")
    print(json.dumps(report.to_dict(), indent=2)[:1500])


if __name__ == "__main__":
    main()
