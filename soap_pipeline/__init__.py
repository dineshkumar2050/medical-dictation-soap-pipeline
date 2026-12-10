"""Medical dictation -> transcript -> SOAP note pipeline.

Modules
-------
audio       : decode any audio file to 16 kHz mono float32 (via ffmpeg)
transcribe  : local speech-to-text with faster-whisper (no audio leaves the machine)
soap        : transcript -> structured SOAP note with a local LLM (llama.cpp / Ollama)
validate    : rule-based logic checks (Subjective vs Objective leakage, grounding)
render      : SOAP JSON -> Markdown
"""

__version__ = "1.0.0"
