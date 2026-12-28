# TYLER Voice and AI Benchmark Report

**Date:** 2026-12-28

## Phase 2 Test Evidence

The following focused test command passed:

```powershell
backend\venv\Scripts\python.exe -m pytest backend\tests\unit\test_llm_router.py backend\tests\integration\test_voice_flow.py backend\tests\unit\test_stt_warmup.py backend\tests\unit\test_chat_tool_streaming.py -v
```

Result: **17 passed, 0 failed**.

## Provider Status

Live provider probe:

| Provider | Probe Result |
|---|---|
| Ollama | Available |
| Ollama model | `qwen2.5:3b` |
| NVIDIA | Unavailable |
| Gemini | Configuration probe available |

The active provider mode is `auto`.

## 20 Text Streaming Requests

Executed 20 real streaming requests through `LLMService.stream` with a short constrained response.

| Metric | Result |
|---|---|
| Successful requests | 20 |
| Failed requests | 0 |
| Cold first request | 15.544 seconds |
| Warm median total time | 0.625 seconds |
| Median time to first token | 0.345 seconds |
| Ollama successes | 20 |
| NVIDIA successes | 0 |
| Gemini successes | 0 |

## 20 Voice STT Requests

Executed 20 real Faster-Whisper transcriptions of `backend/sample_english_speech.wav`.

| Metric | Result |
|---|---|
| Successful requests | 20 |
| Failed requests | 0 |
| Cold first transcription | 5.890 seconds |
| Warm median transcription time | 1.563 seconds |
| Median transcription time | 1.603 seconds |

## 20 TTS Requests

Executed 20 real synthesis calls through the configured TTS service.

| Metric | Result |
|---|---|
| Successful requests | 20 |
| Failed requests | 0 |
| Cold first synthesis | 12.999 seconds |
| Warm median synthesis time | 0.308 seconds |
| Output format | MP3 |
| ElevenLabs configured | Yes |
| Local pyttsx3 configured | Yes |

The successful MP3 output identifies the ElevenLabs path for this benchmark. Local pyttsx3 fallback remains exercised by the TTS unit tests.

## Provider Switching and Fallback

- Ollama handled all live text benchmark requests.
- NVIDIA was unavailable.
- Gemini was not used for the live benchmark.
- Existing unit coverage verifies provider chain selection and fallback behavior.
- No live fallback to Ollama was needed for text benchmarks because Ollama was the first healthy auto-mode provider.

## Memory Consumption

A final process snapshot recorded the Ollama process at 72 MB private memory and 5.1 MB working set. The Python benchmark process had exited before the snapshot, so no persistent Python-process memory baseline is available. This is a point-in-time process snapshot, not an end-to-end peak-memory measurement.

## Blockers

- NVIDIA has no live availability in this environment.
- Gemini live-generation credentials and response behavior were not measured in this benchmark.
