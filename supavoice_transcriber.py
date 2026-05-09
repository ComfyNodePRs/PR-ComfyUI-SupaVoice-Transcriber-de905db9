from __future__ import annotations

import base64
import json
import math
import os
import pkgutil
import subprocess
import sys
import tempfile
import zipimport
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import requests
import soundfile as sf
import torch
from dotenv import load_dotenv


DATA_ROOT = Path(os.environ.get("SUPAVOICE_DATA_ROOT", r"E:\SupaVoiceData"))
TRANSCRIPT_ROOT = DATA_ROOT / "comfy_transcripts"
EXTRACT_ROOT = DATA_ROOT / "comfy_voice_extract"
MEDIA_TRIM_ROOT = DATA_ROOT / "comfy_media_trim"
CONVERT_ROOT = DATA_ROOT / "comfy_audio_convert"
TRANSCRIPT_ROOT.mkdir(parents=True, exist_ok=True)
EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
MEDIA_TRIM_ROOT.mkdir(parents=True, exist_ok=True)
CONVERT_ROOT.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", r"E:\models\huggingface")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"E:\models\huggingface\hub")
os.environ.setdefault("TORCH_HOME", r"E:\models\torch")
os.environ.setdefault("XDG_CACHE_HOME", r"E:\cache")


def _mapping_pick(mapping: Mapping, *keys: str) -> Any:
    for key in keys:
        try:
            value = mapping[key]
        except KeyError:
            continue
        if value is not None:
            return value
    return None


def _as_mono_numpy(audio: Any) -> tuple[Any, int]:
    if isinstance(audio, (list, tuple)) and len(audio) == 1:
        return _as_mono_numpy(audio[0])

    if isinstance(audio, (str, Path)):
        samples, sample_rate = sf.read(str(audio), dtype="float32", always_2d=True)
        return samples.mean(axis=1), int(sample_rate)

    if not isinstance(audio, Mapping):
        if hasattr(audio, "waveform") and hasattr(audio, "sample_rate"):
            audio = {"waveform": audio.waveform, "sample_rate": audio.sample_rate}
        elif hasattr(audio, "samples") and hasattr(audio, "sample_rate"):
            audio = {"waveform": audio.samples, "sample_rate": audio.sample_rate}
        else:
            raise ValueError(
                "Expected ComfyUI AUDIO dict/path/object with waveform and sample_rate. "
                f"Got {type(audio).__name__}."
            )

    waveform = _mapping_pick(audio, "waveform", "samples", "audio")
    sample_rate = _mapping_pick(audio, "sample_rate", "samplerate", "sr")
    if waveform is None or sample_rate is None:
        try:
            keys = list(audio.keys())
        except Exception:
            keys = list(audio)
        raise ValueError(
            "Expected ComfyUI AUDIO with waveform/samples and sample_rate. "
            f"Got {type(audio).__name__} keys: {keys}"
        )

    sample_rate = int(sample_rate)
    if isinstance(waveform, torch.Tensor):
        tensor = waveform.detach().float().cpu()
        if tensor.dim() == 3:
            tensor = tensor[0]
        if tensor.dim() == 2:
            tensor = tensor.mean(dim=0)
        return tensor.numpy(), sample_rate

    try:
        import numpy as np

        array = np.asarray(waveform, dtype="float32")
        if array.ndim == 2:
            if array.shape[0] <= array.shape[1]:
                array = array.mean(axis=0)
            else:
                array = array.mean(axis=1)
        return array, sample_rate
    except Exception as exc:
        raise ValueError(f"Unsupported waveform type: {type(waveform).__name__}") from exc


def _as_audio_tensor(audio: Any) -> tuple[torch.Tensor, int]:
    if isinstance(audio, (list, tuple)) and len(audio) == 1:
        return _as_audio_tensor(audio[0])

    if isinstance(audio, (str, Path)):
        samples, sample_rate = sf.read(str(audio), dtype="float32", always_2d=True)
        return torch.from_numpy(samples.T).float(), int(sample_rate)

    if not isinstance(audio, Mapping):
        if hasattr(audio, "waveform") and hasattr(audio, "sample_rate"):
            audio = {"waveform": audio.waveform, "sample_rate": audio.sample_rate}
        elif hasattr(audio, "samples") and hasattr(audio, "sample_rate"):
            audio = {"waveform": audio.samples, "sample_rate": audio.sample_rate}
        else:
            raise ValueError(
                "Expected ComfyUI AUDIO dict/path/object with waveform and sample_rate. "
                f"Got {type(audio).__name__}."
            )

    waveform = _mapping_pick(audio, "waveform", "samples", "audio")
    sample_rate = _mapping_pick(audio, "sample_rate", "samplerate", "sr")
    if waveform is None or sample_rate is None:
        try:
            keys = list(audio.keys())
        except Exception:
            keys = list(audio)
        raise ValueError(
            "Expected ComfyUI AUDIO with waveform/samples and sample_rate. "
            f"Got {type(audio).__name__} keys: {keys}"
        )

    tensor = waveform.detach().float().cpu() if isinstance(waveform, torch.Tensor) else torch.as_tensor(waveform).float()
    if tensor.dim() == 3:
        tensor = tensor[0]
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 2:
        raise ValueError(f"Expected waveform with 1, 2, or 3 dims. Got shape {tuple(tensor.shape)}")
    if tensor.shape[0] > tensor.shape[1]:
        tensor = tensor.T
    return tensor.contiguous(), int(sample_rate)


def _convert_channels(tensor: torch.Tensor, channel_mode: str) -> torch.Tensor:
    if channel_mode == "mono":
        return tensor.mean(dim=0, keepdim=True)
    if channel_mode == "stereo":
        if tensor.shape[0] == 1:
            return tensor.repeat(2, 1)
        if tensor.shape[0] > 2:
            return tensor[:2]
    return tensor


def _resample_tensor(tensor: torch.Tensor, sample_rate: int, target_sample_rate: int) -> tuple[torch.Tensor, int]:
    target_sample_rate = int(target_sample_rate)
    if target_sample_rate <= 0 or target_sample_rate == int(sample_rate):
        return tensor, int(sample_rate)
    try:
        import torchaudio.functional as F

        return F.resample(tensor, int(sample_rate), target_sample_rate), target_sample_rate
    except Exception as exc:
        raise RuntimeError(
            f"Could not resample audio from {sample_rate} to {target_sample_rate}. "
            "Set target_sample_rate to 0 to keep the original rate."
        ) from exc


def _write_temp_wav(audio: dict[str, Any]) -> Path:
    samples, sample_rate = _as_mono_numpy(audio)
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir=str(TRANSCRIPT_ROOT))
    handle.close()
    path = Path(handle.name)
    sf.write(path, samples, sample_rate)
    return path


def _audio_from_wav(path: Path, gain: float = 1.0) -> dict[str, Any]:
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    tensor = torch.from_numpy(samples.T).float()
    if gain != 1.0:
        tensor = (tensor * gain).clamp(-1.0, 1.0)
    return {"waveform": tensor.unsqueeze(0), "sample_rate": sample_rate}


def _write_outputs(prefix: str, text: str, payload: dict[str, Any]) -> tuple[str, str]:
    safe_prefix = "".join(char if char.isalnum() or char in "._-" else "_" for char in prefix).strip("_")
    if not safe_prefix:
        safe_prefix = "transcript"
    txt_path = TRANSCRIPT_ROOT / f"{safe_prefix}.txt"
    json_path = TRANSCRIPT_ROOT / f"{safe_prefix}.json"
    txt_path.write_text(text, encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(txt_path), str(json_path)


def _write_audio_tensor(path: Path, tensor: torch.Tensor, sample_rate: int, gain: float = 1.0) -> None:
    tensor = tensor.detach().float().cpu()
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    if gain != 1.0:
        tensor = (tensor * gain).clamp(-1.0, 1.0)
    array = tensor.T.numpy()
    sf.write(path, array, sample_rate, subtype="PCM_16")


def _safe_name(value: str, fallback: str) -> str:
    safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in value).strip("_")
    return safe or fallback


def _extract_media_audio(
    media_path: str,
    start_seconds: float,
    duration_seconds: float,
    sample_rate: int,
    output_prefix: str,
    channel_mode: str = "stereo",
    output_root: Path = MEDIA_TRIM_ROOT,
) -> Path:
    source = Path(media_path.strip().strip('"'))
    if not source.exists():
        raise FileNotFoundError(f"Media file does not exist: {source}")

    safe_prefix = _safe_name(output_prefix, "media_clip")
    safe_stem = _safe_name(source.stem, "source")
    out_path = output_root / f"{safe_prefix}_{safe_stem}_{start_seconds:.3f}_{duration_seconds:.3f}.wav"
    channel_count = {"mono": "1", "stereo": "2"}.get(channel_mode, "2")

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
    ]
    if start_seconds > 0:
        command += ["-ss", f"{start_seconds:.6f}"]
    if duration_seconds > 0:
        command += ["-t", f"{duration_seconds:.6f}"]
    command += [
        "-vn",
        "-ac",
        channel_count,
        "-ar",
        str(int(sample_rate)),
        "-f",
        "wav",
        str(out_path),
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "ffmpeg failed to extract audio.\n"
            f"Command: {' '.join(command)}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )
    return out_path


def _parse_fraction(value: str | None, fallback: float = 0.0) -> float:
    if not value or value == "0/0":
        return fallback
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        denominator_float = float(denominator)
        if denominator_float == 0:
            return fallback
        return float(numerator) / denominator_float
    return float(value)


def _probe_media(media_path: str) -> dict[str, Any]:
    source = Path(media_path.strip().strip('"'))
    if not source.exists():
        raise FileNotFoundError(f"Media file does not exist: {source}")

    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(source),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {source}\n{result.stderr}")

    payload = json.loads(result.stdout)
    video_stream = next((stream for stream in payload.get("streams", []) if stream.get("codec_type") == "video"), None)
    audio_stream = next((stream for stream in payload.get("streams", []) if stream.get("codec_type") == "audio"), None)
    if not video_stream:
        raise ValueError(f"No video stream found in {source}")

    source_fps = _parse_fraction(video_stream.get("avg_frame_rate"), 0.0)
    if source_fps <= 0:
        source_fps = _parse_fraction(video_stream.get("r_frame_rate"), 30.0)

    duration = 0.0
    for candidate in (video_stream.get("duration"), payload.get("format", {}).get("duration")):
        if candidate:
            duration = float(candidate)
            break

    return {
        "path": str(source),
        "width": int(video_stream.get("width", 0)),
        "height": int(video_stream.get("height", 0)),
        "fps": float(source_fps),
        "duration": float(duration),
        "has_audio": audio_stream is not None,
        "video_codec": video_stream.get("codec_name"),
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
    }


def _effective_duration(start_seconds: float, end_seconds: float, duration_seconds: float, source_duration: float) -> float:
    if duration_seconds > 0:
        return duration_seconds
    if end_seconds > start_seconds:
        return end_seconds - start_seconds
    if source_duration > start_seconds:
        return source_duration - start_seconds
    return 0.0


def _target_size(source_width: int, source_height: int, output_width: int, output_height: int) -> tuple[int, int]:
    if output_width <= 0 and output_height <= 0:
        return source_width, source_height
    if output_width <= 0:
        output_width = int(round(source_width * (output_height / source_height)))
    if output_height <= 0:
        output_height = int(round(source_height * (output_width / source_width)))
    return max(1, int(output_width)), max(1, int(output_height))


def _load_video_frames(
    media_path: str,
    start_seconds: float,
    duration_seconds: float,
    fps: float,
    output_width: int,
    output_height: int,
    max_frames: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    import numpy as np

    probe = _probe_media(media_path)
    width, height = _target_size(probe["width"], probe["height"], output_width, output_height)
    target_fps = float(fps) if float(fps) > 0 else float(probe["fps"] or 30.0)

    filters = [f"fps={target_fps:.6f}"]
    if width != probe["width"] or height != probe["height"]:
        filters.append(f"scale={width}:{height}:flags=lanczos")

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{float(start_seconds):.6f}",
        "-i",
        str(Path(media_path.strip().strip('"'))),
    ]
    if duration_seconds > 0:
        command += ["-t", f"{float(duration_seconds):.6f}"]
    command += ["-vf", ",".join(filters)]
    if int(max_frames) > 0:
        command += ["-frames:v", str(int(max_frames))]
    command += ["-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]

    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg failed to load video frames.\nCommand: {' '.join(command)}\n{stderr}")

    frame_bytes = width * height * 3
    frame_count = len(result.stdout) // frame_bytes
    if frame_count <= 0:
        raise ValueError("No video frames were decoded. Check start/duration/fps settings.")

    array = np.frombuffer(result.stdout[: frame_count * frame_bytes], dtype=np.uint8)
    array = array.reshape((frame_count, height, width, 3)).astype("float32") / 255.0
    images = torch.from_numpy(array)
    metadata = {
        **probe,
        "start_seconds": float(start_seconds),
        "duration_seconds": float(duration_seconds),
        "output_width": width,
        "output_height": height,
        "output_fps": target_fps,
        "frame_count": int(frame_count),
    }
    return images, metadata


def _openrouter_key(env_path: str) -> str:
    if env_path:
        load_dotenv(env_path)
    load_dotenv(r"E:\git\SupaVoice\.env")
    key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPEN_ROUTER") or os.getenv("OPENROUTER")
    if not key:
        raise ValueError("Missing OPENROUTER_API_KEY or OPEN_ROUTER in .env.")
    return key


def _transcribe_openrouter(audio_path: Path, model: str, env_path: str) -> tuple[str, dict[str, Any]]:
    audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {_openrouter_key(env_path)}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://127.0.0.1:8188",
            "X-Title": "ComfyUI SupaVoice Transcriber",
        },
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Transcribe this audio for TTS/voice-cloning dataset labeling. "
                                "If Burmese/Myanmar, return accurate Burmese script. "
                                "Return only the transcript text, no markdown, no translation."
                            ),
                        },
                        {
                            "type": "input_audio",
                            "input_audio": {"data": audio_b64, "format": "wav"},
                        },
                    ],
                }
            ],
            "temperature": 0.0,
        },
        timeout=180,
    )
    response.raise_for_status()
    payload = response.json()
    text = payload["choices"][0]["message"]["content"].strip()
    return text, payload


def _transcribe_faster_whisper(
    audio_path: Path,
    model_size: str,
    language: str,
    compute_type: str,
    beam_size: int,
) -> tuple[str, dict[str, Any]]:
    # Some older pkg_resources builds still referenced pkgutil.ImpImporter,
    # which disappeared in Python 3.12. Comfy envs often carry that combo.
    if not hasattr(pkgutil, "ImpImporter"):
        pkgutil.ImpImporter = zipimport.zipimporter

    from faster_whisper import WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        download_root=os.environ.get("HF_HOME", r"E:\models\huggingface"),
    )
    segments, info = model.transcribe(
        str(audio_path),
        language=None if language == "auto" else language,
        vad_filter=True,
        beam_size=beam_size,
    )
    rows = [
        {
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "text": segment.text.strip(),
        }
        for segment in segments
    ]
    text = "\n".join(row["text"] for row in rows if row["text"]).strip()
    payload = {
        "backend": "faster-whisper",
        "model": model_size,
        "language": info.language,
        "language_probability": float(info.language_probability),
        "segments": rows,
    }
    return text, payload


def _transcribe_hf_whisper(
    audio_path: Path,
    model_id: str,
    language: str,
    chunk_seconds: int,
) -> tuple[str, dict[str, Any]]:
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model_id,
        device=device,
    )
    generate_kwargs = {"task": "transcribe"}
    if language != "auto":
        generate_kwargs["language"] = "myanmar" if language == "my" else language

    output = pipe(
        str(audio_path),
        chunk_length_s=chunk_seconds,
        generate_kwargs=generate_kwargs,
        return_timestamps=True,
    )
    text = output["text"].strip()
    payload = {
        "backend": "transformers",
        "model": model_id,
        "language": language,
        "output": output,
    }
    return text, payload


class SupaVoiceMediaAudioTrim:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "media_path": ("STRING", {"default": r"E:\git\SupaVoice\input\new_test.mp4"}),
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.05}),
                "duration_seconds": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 86400.0, "step": 0.05}),
                "sample_rate": ("INT", {"default": 16000, "min": 8000, "max": 48000, "step": 1000}),
                "output_prefix": ("STRING", {"default": "supavoice_clip"}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "wav_path")
    FUNCTION = "trim"
    CATEGORY = "SupaVoice/audio"

    def trim(self, media_path, start_seconds, duration_seconds, sample_rate, output_prefix):
        wav_path = _extract_media_audio(
            media_path,
            float(start_seconds),
            float(duration_seconds),
            int(sample_rate),
            output_prefix,
        )
        return (_audio_from_wav(wav_path), str(wav_path))


class SupaVoiceVideoLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "media_path": ("STRING", {"default": r"E:\git\SupaVoice\input\new_test.mp4"}),
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.05}),
                "end_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.05}),
                "duration_seconds": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 86400.0, "step": 0.05}),
                "fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0, "step": 0.5}),
                "width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 8}),
                "height": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 8}),
                "max_frames": ("INT", {"default": 120, "min": 1, "max": 4096, "step": 1}),
                "audio_sample_rate": ("INT", {"default": 16000, "min": 8000, "max": 48000, "step": 1000}),
                "audio_channels": (["mono", "stereo"], {"default": "stereo"}),
                "output_prefix": ("STRING", {"default": "supavoice_video"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "STRING", "FLOAT", "INT")
    RETURN_NAMES = ("images", "audio", "audio_path", "metadata_json", "fps", "frame_count")
    FUNCTION = "load"
    CATEGORY = "SupaVoice/video"

    def load(
        self,
        media_path,
        start_seconds,
        end_seconds,
        duration_seconds,
        fps,
        width,
        height,
        max_frames,
        audio_sample_rate,
        audio_channels,
        output_prefix,
    ):
        probe = _probe_media(media_path)
        duration = _effective_duration(
            float(start_seconds),
            float(end_seconds),
            float(duration_seconds),
            float(probe["duration"]),
        )
        if duration <= 0 and int(max_frames) > 0:
            target_fps = float(fps) if float(fps) > 0 else float(probe["fps"] or 30.0)
            duration = int(max_frames) / target_fps

        images, metadata = _load_video_frames(
            media_path,
            float(start_seconds),
            duration,
            float(fps),
            int(width),
            int(height),
            int(max_frames),
        )

        audio_path = ""
        if probe["has_audio"]:
            audio_wav = _extract_media_audio(
                media_path,
                float(start_seconds),
                duration,
                int(audio_sample_rate),
                output_prefix,
                channel_mode=audio_channels,
                output_root=MEDIA_TRIM_ROOT,
            )
            audio = _audio_from_wav(audio_wav)
            audio_path = str(audio_wav)
        else:
            sample_rate = int(audio_sample_rate)
            audio_samples = max(1, int(round(duration * sample_rate)))
            channel_count = 1 if audio_channels == "mono" else 2
            audio = {"waveform": torch.zeros(1, channel_count, audio_samples), "sample_rate": sample_rate}

        metadata["audio_path"] = audio_path
        metadata_json = json.dumps(metadata, ensure_ascii=False, indent=2)
        return (images, audio, audio_path, metadata_json, float(metadata["output_fps"]), int(metadata["frame_count"]))


class SupaVoiceAudioToWav:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "output_prefix": ("STRING", {"default": "supavoice_audio"}),
                "target_sample_rate": ("INT", {"default": 0, "min": 0, "max": 48000, "step": 1000}),
                "channel_mode": (["keep", "mono", "stereo"], {"default": "keep"}),
                "gain": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING", "INT")
    RETURN_NAMES = ("audio", "wav_path", "sample_rate")
    FUNCTION = "convert"
    CATEGORY = "SupaVoice/audio"

    def convert(self, audio, output_prefix, target_sample_rate, channel_mode, gain):
        tensor, sample_rate = _as_audio_tensor(audio)
        tensor = _convert_channels(tensor, channel_mode)
        tensor, sample_rate = _resample_tensor(tensor, sample_rate, int(target_sample_rate))

        safe_prefix = _safe_name(output_prefix, "supavoice_audio")
        out_path = CONVERT_ROOT / f"{safe_prefix}_{sample_rate}hz.wav"
        _write_audio_tensor(out_path, tensor, sample_rate, gain=float(gain))
        return (_audio_from_wav(out_path), str(out_path), int(sample_rate))


class SupaVoiceWavToAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "media_path": ("STRING", {"default": r"E:\git\SupaVoice\input\new_test.mp4"}),
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.05}),
                "duration_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.05}),
                "target_sample_rate": ("INT", {"default": 16000, "min": 8000, "max": 48000, "step": 1000}),
                "channel_mode": (["mono", "stereo"], {"default": "stereo"}),
                "output_prefix": ("STRING", {"default": "supavoice_loaded"}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING", "INT")
    RETURN_NAMES = ("audio", "wav_path", "sample_rate")
    FUNCTION = "convert"
    CATEGORY = "SupaVoice/audio"

    def convert(self, media_path, start_seconds, duration_seconds, target_sample_rate, channel_mode, output_prefix):
        wav_path = _extract_media_audio(
            media_path,
            float(start_seconds),
            float(duration_seconds),
            int(target_sample_rate),
            output_prefix,
            channel_mode=channel_mode,
            output_root=CONVERT_ROOT,
        )
        audio = _audio_from_wav(wav_path)
        return (audio, str(wav_path), int(audio["sample_rate"]))


class SupaVoiceExtractVocals:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "model": (
                    [
                        "htdemucs",
                        "htdemucs_ft",
                        "mdx_extra",
                        "mdx_extra_q",
                    ],
                    {"default": "htdemucs_ft"},
                ),
                "output_prefix": ("STRING", {"default": "supavoice_vocals"}),
                "gain": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.05}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "demucs_python": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("vocals", "vocals_path", "other_path")
    FUNCTION = "extract"
    CATEGORY = "SupaVoice/audio"

    def extract(self, audio, model, output_prefix, gain, device, demucs_python):
        source_wav = _write_temp_wav(audio)
        safe_prefix = "".join(char if char.isalnum() or char in "._-" else "_" for char in output_prefix).strip("_")
        if not safe_prefix:
            safe_prefix = "supavoice_vocals"

        run_dir = EXTRACT_ROOT / safe_prefix
        run_dir.mkdir(parents=True, exist_ok=True)

        try:
            from demucs.apply import apply_model
            from demucs.pretrained import get_model
            from demucs.separate import load_track

            selected_device = device if device == "cpu" or torch.cuda.is_available() else "cpu"
            model_obj = get_model(model)
            model_obj.to(selected_device)
            model_obj.eval()

            wav = load_track(source_wav, model_obj.audio_channels, model_obj.samplerate)
            wav = wav.to(selected_device)
            ref = wav.mean(0)
            ref_mean = ref.mean()
            ref_std = ref.std()
            if float(ref_std.detach().cpu()) > 1e-8:
                wav = (wav - ref_mean) / ref_std

            with torch.no_grad():
                sources = apply_model(
                    model_obj,
                    wav[None],
                    device=selected_device,
                    shifts=1,
                    split=True,
                    overlap=0.25,
                    progress=True,
                )[0]

            if float(ref_std.detach().cpu()) > 1e-8:
                sources = sources * ref_std + ref_mean

            source_names = list(model_obj.sources)
            if "vocals" not in source_names:
                raise ValueError(f"Demucs model {model} has no vocals stem. Sources: {source_names}")

            vocals_index = source_names.index("vocals")
            vocals = sources[vocals_index].detach().cpu()
            other = torch.zeros_like(vocals)
            for index, stem in enumerate(sources):
                if index != vocals_index:
                    other += stem.detach().cpu()

            stem_dir = run_dir / model / source_wav.stem
            stem_dir.mkdir(parents=True, exist_ok=True)
            vocals_path = stem_dir / "vocals.wav"
            other_path = stem_dir / "no_vocals.wav"
            _write_audio_tensor(vocals_path, vocals, int(model_obj.samplerate), gain=gain)
            _write_audio_tensor(other_path, other, int(model_obj.samplerate))
            vocals_audio = _audio_from_wav(vocals_path, gain=gain)
            return (vocals_audio, str(vocals_path), str(other_path))
        finally:
            try:
                source_wav.unlink(missing_ok=True)
            except OSError:
                pass


class SupaVoiceLocalWhisperTranscriber:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "language": (["auto", "my", "en"], {"default": "my"}),
                "whisper_model": (
                    ["small", "medium", "large-v3", "large-v3-turbo"],
                    {"default": "large-v3-turbo"},
                ),
                "compute_type": (["float16", "int8_float16", "int8"], {"default": "float16"}),
                "beam_size": ("INT", {"default": 5, "min": 1, "max": 10}),
                "output_prefix": ("STRING", {"default": "local_whisper_label"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("transcript", "txt_path", "json_path")
    FUNCTION = "transcribe"
    CATEGORY = "SupaVoice/audio"

    def transcribe(self, audio, language, whisper_model, compute_type, beam_size, output_prefix):
        wav_path = _write_temp_wav(audio)
        try:
            text, payload = _transcribe_faster_whisper(
                wav_path,
                whisper_model,
                language,
                compute_type,
                beam_size,
            )
            txt_path, json_path = _write_outputs(output_prefix, text, payload)
            return (text, txt_path, json_path)
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass


class SupaVoiceHFWhisperTranscriber:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "model_id": (
                    [
                        "chuuhtetnaing/whisper-small-myanmar",
                        "chuuhtetnaing/whisper-medium-myanmar",
                        "chuuhtetnaing/whisper-large-v3-myanmar",
                        "chuuhtetnaing/whisper-tiny-myanmar",
                        "openai/whisper-large-v3-turbo",
                        "openai/whisper-large-v3",
                    ],
                    {"default": "chuuhtetnaing/whisper-small-myanmar"},
                ),
                "language": (["auto", "my", "en"], {"default": "my"}),
                "chunk_seconds": ("INT", {"default": 20, "min": 5, "max": 60}),
                "output_prefix": ("STRING", {"default": "hf_whisper_label"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("transcript", "txt_path", "json_path")
    FUNCTION = "transcribe"
    CATEGORY = "SupaVoice/audio"

    def transcribe(self, audio, model_id, language, chunk_seconds, output_prefix):
        wav_path = _write_temp_wav(audio)
        try:
            text, payload = _transcribe_hf_whisper(wav_path, model_id, language, chunk_seconds)
            txt_path, json_path = _write_outputs(output_prefix, text, payload)
            return (text, txt_path, json_path)
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass


class SupaVoiceOpenRouterTranscriber:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "openrouter_model": (
                    [
                        "google/gemini-2.5-pro",
                        "google/gemini-2.5-flash",
                        "google/gemini-3.1-pro-preview",
                    ],
                    {"default": "google/gemini-2.5-pro"},
                ),
                "output_prefix": ("STRING", {"default": "supavoice_label"}),
                "env_path": ("STRING", {"default": r"E:\git\SupaVoice\.env"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("transcript", "txt_path", "json_path")
    FUNCTION = "transcribe"
    CATEGORY = "SupaVoice/audio"

    def transcribe(
        self,
        audio,
        openrouter_model,
        output_prefix,
        env_path,
    ):
        wav_path = _write_temp_wav(audio)
        try:
            text, payload = _transcribe_openrouter(wav_path, openrouter_model, env_path)
            txt_path, json_path = _write_outputs(output_prefix, text, payload)
            return (text, txt_path, json_path)
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass


class SupaVoiceSaveTranscript:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transcript": ("STRING", {"multiline": True}),
                "output_prefix": ("STRING", {"default": "edited_transcript"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("transcript", "txt_path")
    FUNCTION = "save"
    CATEGORY = "SupaVoice/audio"

    def save(self, transcript, output_prefix):
        txt_path, _ = _write_outputs(output_prefix, transcript.strip(), {"text": transcript.strip()})
        return (transcript.strip(), txt_path)


NODE_CLASS_MAPPINGS = {
    "SupaVoiceMediaAudioTrim": SupaVoiceMediaAudioTrim,
    "SupaVoiceVideoLoader": SupaVoiceVideoLoader,
    "SupaVoiceAudioToWav": SupaVoiceAudioToWav,
    "SupaVoiceWavToAudio": SupaVoiceWavToAudio,
    "SupaVoiceExtractVocals": SupaVoiceExtractVocals,
    "SupaVoiceLocalWhisperTranscriber": SupaVoiceLocalWhisperTranscriber,
    "SupaVoiceHFWhisperTranscriber": SupaVoiceHFWhisperTranscriber,
    "SupaVoiceOpenRouterTranscriber": SupaVoiceOpenRouterTranscriber,
    "SupaVoiceSaveTranscript": SupaVoiceSaveTranscript,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SupaVoiceMediaAudioTrim": "SupaVoice Media Audio Trim",
    "SupaVoiceVideoLoader": "SupaVoice Video Loader",
    "SupaVoiceAudioToWav": "SupaVoice Audio to WAV",
    "SupaVoiceWavToAudio": "SupaVoice WAV/Media to Audio",
    "SupaVoiceExtractVocals": "SupaVoice Extract Vocals",
    "SupaVoiceLocalWhisperTranscriber": "SupaVoice Local Whisper Transcriber",
    "SupaVoiceHFWhisperTranscriber": "SupaVoice HF Whisper Transcriber",
    "SupaVoiceOpenRouterTranscriber": "SupaVoice Gemini/OpenRouter Transcriber",
    "SupaVoiceSaveTranscript": "SupaVoice Save Transcript",
}
