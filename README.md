# Medical Dictation → Transcript → SOAP Note

A local, privacy-first pipeline for the **Talisman Solutions technical assessment**:

1. **Part A – Speech-to-text:** turns `sample_dictation.mp3` into a verbatim transcript with **faster-whisper** (Whisper `medium.en`) running on-device.
2. **Part B – Text-to-SOAP:** turns the transcript into a structured **SOAP note** (JSON + Markdown) with a **local LLM** (Qwen2.5-7B-Instruct, 4-bit GGUF via `llama-cpp-python`, or any Ollama model). The output is constrained by a JSON schema.
3. **Bonus – Logic check:** a deterministic validator that keeps patient-reported (Subjective) information out of Objective. It also flags items not grounded in the transcript.

No audio or text is sent to a cloud API, so PHI never leaves the machine.

## Deliverables

| Deliverable | Path |
|---|---|
| Jupyter notebook (load audio → transcribe → SOAP → validate) | [`notebooks/soap_pipeline.ipynb`](notebooks/soap_pipeline.ipynb) |
| Raw transcript | [`outputs/transcript.txt`](outputs/transcript.txt) (+ timestamps and confidence in [`outputs/transcript_segments.json`](outputs/transcript_segments.json)) |
| Final SOAP note | [`outputs/soap_note.md`](outputs/soap_note.md) and [`outputs/soap_note.json`](outputs/soap_note.json) |
| Raw LLM output before validation | [`outputs/soap_note_raw_llm.json`](outputs/soap_note_raw_llm.json) |
| Logic-check report | [`outputs/validation_report.json`](outputs/validation_report.json) |
| Reusable code | [`soap_pipeline/`](soap_pipeline), CLI [`run_pipeline.py`](run_pipeline.py), tests [`tests/`](tests) |

## Project structure

```
soap_pipeline/
  audio.py        # ffmpeg decode -> 16 kHz mono float32
  transcribe.py   # Part A: faster-whisper, clinical prompt, VAD, confidence flags
  soap.py         # Part B: schema, prompt (system + one-shot), llama.cpp / Ollama backends
  validate.py     # Bonus: Subjective->Objective leakage, grounding and completeness checks
  render.py       # SOAP JSON -> Markdown
run_pipeline.py   # CLI: audio -> outputs/
notebooks/soap_pipeline.ipynb
tests/test_validate.py
data/             # put sample_dictation.mp3 here (not committed)
outputs/          # generated files
```

## Setup

Requirements: Python 3.10+ and `ffmpeg` (`brew install ffmpeg` / `apt install ffmpeg`).

```bash
git clone https://github.com/dineshkumar2050/medical-dictation-soap-pipeline.git
cd medical-dictation-soap-pipeline
python -m venv .venv && source .venv/bin/activate

# Apple Silicon: build llama.cpp with Metal for GPU acceleration
CMAKE_ARGS="-DGGML_METAL=on" pip install -r requirements.txt
# Linux / Windows CPU:
# pip install -r requirements.txt

cp /path/to/sample_dictation.mp3 data/
```

The first run downloads the models once into the Hugging Face cache: Whisper `medium.en` (~1.5 GB) and Qwen2.5-7B-Instruct Q4_K_M (~4.7 GB).

## Run

**Notebook**

```bash
jupyter notebook notebooks/soap_pipeline.ipynb
```

Set `RUN_ASR = True` and `RUN_LLM = True` in the first cell to recompute everything. With `False`, the notebook loads the saved results in `outputs/`.

**Command line**

```bash
python run_pipeline.py --audio data/sample_dictation.mp3            # full pipeline
python run_pipeline.py --skip-asr                                   # reuse transcript, regenerate the note
python run_pipeline.py --backend ollama --ollama-model llama3.1:8b  # use a local Ollama model instead
python run_pipeline.py --whisper-model large-v3 --device cuda       # higher accuracy on a GPU
```

**Tests**

```bash
pytest -q
```

## Tool selection: why these choices

| Choice | Reason |
|---|---|
| **faster-whisper** (CTranslate2) | Same Whisper weights as OpenAI's open-source model, about 4x faster with int8 on CPU and lower memory, and fully local as the brief prefers. |
| **`medium.en`** | English-only checkpoints are more accurate on English speech. `medium.en` gives the best accuracy per CPU minute: the 13.8-min sample took ~6.7 min on a 2-core CPU. `large-v3` is one flag away on a GPU. |
| **Short clinical `initial_prompt`** | Primes medical spelling (drug names, anatomy, abbreviations). It is deliberately one neutral sentence (see the lessons learnt below). |
| **VAD + beam search 5 + temperature fallback** | Removes silences (a common trigger of Whisper hallucinations) and recovers hard segments. |
| **Confidence flags** | Each segment keeps `avg_logprob`. Low-confidence or suspiciously sparse spans are listed for human review instead of being trusted silently. |
| **Qwen2.5-7B-Instruct, Q4_K_M GGUF** | Among the strongest open models of laptop size at following instructions and producing structured JSON. It runs offline in about 5 GB of RAM (Metal on a Mac). Llama 3.1 8B or Mistral 7B work through the Ollama backend. |
| **JSON-schema constrained decoding** | llama.cpp grammar / Ollama `format`. The note always parses and always has S, O, A and P, with no regex scraping. |
| **`temperature = 0`** | Reproducible notes and fewer invented details. |

## Prompt engineering

The system prompt in [`soap_pipeline/soap.py`](soap_pipeline/soap.py):

* **Defines sections by the source of information**, i.e. who observed it, not by topic. A pain score is a number, but it is still Subjective. This is the most common SOAP error.
* **Handles real encounters, not only monologues.** The sample is a doctor–patient conversation with no speaker labels. Questions come from the clinician and answers from the patient. "No" answers become pertinent negatives (ROS). Clinician-guided exam manoeuvres (palpation, resisted wrist extension, ROM) are Objective.
* **Bans invention:** only facts that are stated; empty lists when something is not mentioned; doses, units and laterality kept exactly as dictated.
* **Uses a one-shot example**, the knee case from the brief, to fix the concise clinical style and standard abbreviations.
* **Fine-grained schema:** Subjective is split into CC/HPI/PMH/meds/allergies/social/family/ROS, and Objective into vitals/exam/diagnostics. This guides the model's classification.
* **Two passes, draft then self-review:** the model drafts the note, then audits the draft against the transcript with a checklist covering missing facts, wrong section, unsupported qualifiers and demographics. On the sample, the review pass fixed the patient's sex (the draft said "male" although she had a C-section). The draft is kept in `_meta.draft` for comparison.

## Bonus: Subjective/Objective logic check

The LLM output is never trusted blindly. [`validate.py`](soap_pipeline/validate.py) runs three deterministic checks after generation:

1. **Subjective leakage.** Each Objective item is scanned for patient-voice cues: *reports, complains of, denies, feels, per patient, history of, pain x/10, home readings…*
   * Purely patient-reported items are **moved** to Subjective → HPI.
   * Items that mix patient report and measurement are **flagged** for review.
2. **Grounding.** Every item must share most of its key words with the transcript. Otherwise it is flagged as a possible hallucination.
3. **Demographics.** If the transcript has sex-specific history (C-section, pregnancy, prostate...) and the note contradicts it, the field is corrected and the change is logged. On the sample this caught the first draft's "male" for a patient who had a C-section.
4. **Completeness.** Empty S/O/A/P sections raise a warning.

Every change is written to `outputs/validation_report.json` and appended to the Markdown note, so a clinician sees exactly what was moved or flagged. The rules are unit-tested.

## Lessons learnt on the sample file

* The first prompt I tried was a long "example dictation" style prompt containing sample vitals. With it, Whisper **skipped the first ~30 s of speech**: the decoder continued the prompt instead of listening. A short, neutral vocabulary prompt fixed this. A *words-per-second* check now flags any long, sparse segment, so a drop like this would be caught automatically.
* The sample is a conversation, not a single-speaker dictation. The prompt was extended to handle unlabelled dialogue and clinician-guided exams.

## Known limitations

* **Missed opening question.** In the full-file run, the clinician's 4-word opening question ("What brings you in?") is not in the transcript. It is transcribed when the first 45 s are processed alone. This is a Whisper chunk-boundary effect; diarization or a GPU `large-v3` run would address it.
* **No speaker labels.** Without diarization, attribution relies on the LLM reading the dialogue. In production I would add `pyannote` diarization.
* **Recall of the 7B model.** I reviewed the final note against the transcript by hand.
  * **Missed:** relieving factors (rest, ibuprofen and an OTC topical helped), full ROM, no medial-elbow tenderness, no redness or swelling on inspection, "otherwise healthy", immunizations up to date, no smoking or marijuana, no sick contacts or travel, and the plan's "no imaging needed (no trauma, low fracture concern)".
  * **Added:** the qualifier "mild" for the lateral tenderness was not dictated.
  * **Fixes:** a larger local model (Qwen2.5-14B/32B or Llama 3.1 70B on a GPU), or a section-by-section extraction pass, would close most of these gaps. The schema and validator stay the same.
* **Memory.** Whisper and the 7B LLM are never resident at the same time: transcription runs in a short-lived child process (`transcribe_isolated`), so the full pipeline also runs on a 7 GB machine. In testing, a single-process run was OOM-killed.
* **Runtime.** The numbers are from a 2-core CPU with no GPU (ASR ~6.7 min, LLM ~13 min for both passes). On an Apple Silicon Mac with Metal, both steps are several times faster.

## Scaling the pipeline

* **Throughput.** ASR workers on GPU nodes use `large-v3` and faster-whisper's `BatchedInferencePipeline`. The LLM is served by vLLM or a llama.cpp server, so ASR and LLM scale independently behind a queue (SQS/Celery).
* **Latency.** Stream audio in chunks during the visit and generate the note when the encounter ends.
* **Accuracy.**
  * Speaker diarization.
  * Medical-term post-correction against RxNorm/SNOMED vocabularies.
  * Evaluation of WER and section-level precision/recall against clinician-signed notes.
* **Compliance.**
  * Models stay inside the private network (HIPAA) and logs are PHI-redacted.
  * Each note records its model versions for audit.
  * Human-in-the-loop review shows the validator flags and the low-confidence transcript spans.

---
Author: Dinesh Kumar · dinesh.kumar.199998888@gmail.com
