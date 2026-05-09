from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import soundfile as sf
import tempfile

logger = logging.getLogger(__name__)

# ─── lazy model cache ────────────────────────────────────────────────────────
_df_model = None
_df_state = None
_re_run_dir: Optional[str] = None


def _get_df():
    global _df_model, _df_state
    if _df_model is None:
        try:
            from df.enhance import enhance as _enhance, init_df
            _df_model, _df_state, _ = init_df()
            logger.info("DeepFilterNet model loaded")
        except ImportError:
            raise ImportError("deepfilternet not installed. Run: pip install deepfilternet")
    return _df_model, _df_state


def _get_re_run_dir():
    global _re_run_dir
    if _re_run_dir is None:
        try:
            import resemble_enhance
            _re_run_dir = str(Path(resemble_enhance.__file__).parent)
            logger.info(f"Resemble Enhance found at {_re_run_dir}")
        except ImportError:
            raise ImportError("resemble-enhance not installed. Run: pip install resemble-enhance")
    return _re_run_dir


# ─── audio helpers ────────────────────────────────────────────────────────────

def _to_mono_float32(waveform: torch.Tensor) -> np.ndarray:
    """Convert ComfyUI [B, C, T] or [C, T] waveform to mono float32 numpy."""
    w = waveform
    if w.dim() == 3:
        w = w[0]                   # [C, T]
    if w.dim() == 2:
        w = w.mean(dim=0)          # [T]
    return w.float().cpu().numpy()


def _resample(audio_np: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio_np
    try:
        import torchaudio
        t = torch.from_numpy(audio_np).unsqueeze(0)
        t = torchaudio.functional.resample(t, orig_sr, target_sr)
        return t.squeeze(0).numpy()
    except Exception:
        # fallback: scipy
        from scipy.signal import resample_poly
        import math
        g = math.gcd(orig_sr, target_sr)
        return resample_poly(audio_np, target_sr // g, orig_sr // g).astype(np.float32)


def _to_comfy_audio(audio_np: np.ndarray, sample_rate: int) -> dict:
    """Wrap mono float32 numpy array back into ComfyUI AUDIO dict."""
    t = torch.from_numpy(audio_np).float()
    t = t.unsqueeze(0).unsqueeze(0)   # [1, 1, T]
    return {"waveform": t, "sample_rate": sample_rate}


# ─── node ─────────────────────────────────────────────────────────────────────

class SupaVoiceDenoiser:
    """
    Noise suppression node for cleaning audio before ASR or voice cloning.

    DeepFilterNet:  Fast, ~50MB, excellent for speech. atten_db controls how
                    aggressively noise is suppressed (100 = full, 0 = bypass).

    Resemble Enhance: Heavier (~1GB), also upscales speech quality. Ideal when
                    audio quality directly affects voice clone fidelity.
                    lambd: 1.0 = full denoise, 0.0 = enhance-only (no denoise).
    """

    CATEGORY = "audio/processing"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "backend": (["DeepFilterNet", "Resemble Enhance"],),
            },
            "optional": {
                # DeepFilterNet
                "df_atten_db": ("FLOAT", {
                    "default": 100.0, "min": 0.0, "max": 100.0, "step": 5.0,
                    "tooltip": "DeepFilterNet: max noise attenuation in dB. 100=full, lower=gentler."
                }),
                # Resemble Enhance
                "re_mode": (["denoise_and_enhance", "denoise_only"], {
                    "tooltip": "Resemble Enhance: denoise_only is faster; denoise_and_enhance also upscales speech."
                }),
                "re_nfe": ("INT", {
                    "default": 32, "min": 4, "max": 128, "step": 4,
                    "tooltip": "Resemble Enhance: quality steps. Higher = better but slower."
                }),
                "re_lambd": ("FLOAT", {
                    "default": 0.9, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Resemble Enhance: 1.0 = full denoise, 0.0 = enhance-only."
                }),
            },
        }

    def run(
        self,
        audio: dict,
        backend: str,
        df_atten_db: float = 100.0,
        re_mode: str = "denoise_and_enhance",
        re_nfe: int = 32,
        re_lambd: float = 0.9,
    ) -> tuple:
        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])

        mono = _to_mono_float32(waveform)

        if backend == "DeepFilterNet":
            out_audio, out_sr = self._run_deepfilternet(mono, sample_rate, df_atten_db)
        else:
            out_audio, out_sr = self._run_resemble(mono, sample_rate, re_mode, re_nfe, re_lambd)

        return (_to_comfy_audio(out_audio, out_sr),)

    # ── DeepFilterNet ─────────────────────────────────────────────────────────

    def _run_deepfilternet(
        self, audio: np.ndarray, sr: int, atten_db: float
    ) -> tuple[np.ndarray, int]:
        from df.enhance import enhance as df_enhance

        model, df_state = _get_df()
        df_sr = df_state.sr()          # 48000

        resampled = _resample(audio, sr, df_sr)

        # df_enhance expects [C, T] tensor
        t = torch.from_numpy(resampled).float().unsqueeze(0)
        enhanced = df_enhance(model, df_state, t, atten_lim_db=atten_db)
        out = enhanced.squeeze(0).cpu().numpy()

        # resample back to original SR if needed
        out = _resample(out, df_sr, sr)
        logger.info(f"DeepFilterNet: suppressed at {atten_db}dB, sr={sr}")
        return out, sr

    # ── Resemble Enhance ──────────────────────────────────────────────────────

    def _run_resemble(
        self,
        audio: np.ndarray,
        sr: int,
        mode: str,
        nfe: int,
        lambd: float,
    ) -> tuple[np.ndarray, int]:
        _get_re_run_dir()   # validates install

        from resemble_enhance.denoiser.inference import denoise
        from resemble_enhance.enhancer.inference import enhance as re_enhance

        device = "cuda" if torch.cuda.is_available() else "cpu"
        t = torch.from_numpy(audio).float()   # [T] — resemble-enhance expects 1D

        if mode == "denoise_only":
            out_t, out_sr = denoise(t, sr, None, device)
        else:
            out_t, out_sr = re_enhance(
                t, sr, device,
                nfe=nfe,
                solver="midpoint",
                lambd=lambd,
                tau=0.5,
            )

        out = out_t.squeeze().cpu().numpy()
        logger.info(f"Resemble Enhance ({mode}): nfe={nfe}, lambd={lambd}, out_sr={out_sr}")
        return out, int(out_sr)


# ─── registration ─────────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "SupaVoiceDenoiser": SupaVoiceDenoiser,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SupaVoiceDenoiser": "SupaVoice Denoiser",
}
