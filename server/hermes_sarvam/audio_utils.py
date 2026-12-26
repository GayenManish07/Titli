"""Audio conversion, WAV encode/decode (stdlib wave + numpy), crossfade, and optional ffmpeg transcoding."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np


def float32_to_int16_bytes(audio: np.ndarray) -> bytes:
    """Convert mono float32 audio in [-1, 1] to little-endian int16 PCM bytes."""
    if audio.size == 0:
        return b""
    clean = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(clean, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    return pcm.tobytes()


def int16_bytes_to_float32(pcm: bytes) -> np.ndarray:
    """Convert little-endian int16 PCM bytes to float32 array in [-1, 1]."""
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    aligned = len(pcm) - (len(pcm) % 2)
    if aligned == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(pcm[:aligned], dtype="<i2")
    return arr.astype(np.float32) / 32768.0


def rms_int16(pcm: bytes) -> float:
    """Compute RMS level (0..32767) of raw int16 little-endian mono PCM."""
    aligned = len(pcm) - (len(pcm) % 2)
    if aligned < 2:
        return 0.0
    arr = np.frombuffer(pcm[:aligned], dtype="<i2").astype(np.float64)
    return float(np.sqrt(np.mean(arr * arr)))


def resample_pcm_int16(pcm_int16: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample mono int16 LE PCM from ``src_rate`` to ``dst_rate`` using pure NumPy."""
    if not pcm_int16 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return pcm_int16
    aligned = len(pcm_int16) - (len(pcm_int16) % 2)
    if aligned < 2:
        return b""
    samples = np.frombuffer(pcm_int16[:aligned], dtype="<i2").astype(np.float32)
    n_in = samples.shape[0]
    n_out = max(1, int(round(n_in * (dst_rate / float(src_rate)))))
    if n_in == 1:
        return np.repeat(samples, n_out).astype("<i2").tobytes()
    x_old = np.linspace(0.0, 1.0, num=n_in, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False, dtype=np.float64)
    resampled = np.interp(x_new, x_old, samples.astype(np.float64))
    clipped = np.clip(np.round(resampled), -32768, 32767).astype("<i2")
    return clipped.tobytes()


def crossfade_chunks(
    prev_tail: np.ndarray | None,
    curr: np.ndarray,
    fade_samples: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Smoothly overlap-add ``prev_tail`` with the start of ``curr`` using raised-cosine ramps.

    Returns ``(ready_to_emit, new_tail_to_hold)``.
    """
    if fade_samples <= 0 or curr.size == 0:
        if prev_tail is not None and prev_tail.size > 0:
            return np.concatenate([prev_tail, curr]), None
        return curr, None

    if prev_tail is not None and prev_tail.size > 0:
        n = min(prev_tail.size, curr.size, fade_samples)
        if n > 0:
            t = np.linspace(0.0, np.pi, n, dtype=np.float32)
            fade_out = 0.5 * (1.0 + np.cos(t))
            fade_in = 1.0 - fade_out
            blended = prev_tail[-n:] * fade_out + curr[:n] * fade_in
            prefix = prev_tail[:-n] if prev_tail.size > n else np.zeros(0, dtype=np.float32)
            curr = np.concatenate([prefix, blended, curr[n:]])
        else:
            curr = np.concatenate([prev_tail, curr])

    if curr.size <= fade_samples:
        return np.zeros(0, dtype=np.float32), curr

    return curr[:-fade_samples], curr[-fade_samples:]


def pcm_to_wav_bytes(pcm_int16: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    """Wrap raw int16 little-endian PCM into an in-memory RIFF WAV container."""
    aligned = len(pcm_int16) - (len(pcm_int16) % (2 * max(1, channels)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16[:aligned])
    return buf.getvalue()


def wav_bytes_to_pcm(
    wav_bytes: bytes,
    *,
    target_sample_rate: int | None = None,
) -> tuple[bytes, int]:
    """Decode an in-memory RIFF WAV into mono int16 LE PCM using stdlib ``wave`` + NumPy.

    Returns ``(pcm_int16_bytes, output_sample_rate)``.
    """
    if not wav_bytes:
        return b"", target_sample_rate or 16000

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw_frames = wf.readframes(wf.getnframes())

    if not raw_frames:
        return b"", target_sample_rate or sample_rate

    if sampwidth == 2:
        arr = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32)
    elif sampwidth == 1:
        # 8-bit WAV is unsigned [0..255]
        arr = (np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0) * 256.0
    elif sampwidth == 4:
        arr = (np.frombuffer(raw_frames, dtype="<i4").astype(np.float64) / 65536.0).astype(np.float32)
    elif sampwidth == 3:
        # 24-bit signed little-endian PCM
        b = np.frombuffer(raw_frames, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        arr = (signed.astype(np.float64) / 256.0).astype(np.float32)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        usable = (arr.size // n_channels) * n_channels
        arr = arr[:usable].reshape(-1, n_channels).mean(axis=1)

    pcm_bytes = np.clip(np.round(arr), -32768, 32767).astype("<i2").tobytes()
    out_rate = sample_rate
    if target_sample_rate and target_sample_rate != sample_rate:
        pcm_bytes = resample_pcm_int16(pcm_bytes, sample_rate, target_sample_rate)
        out_rate = target_sample_rate
    return pcm_bytes, out_rate


def decode_audio_to_pcm16k(raw: bytes, filename: str = "audio.wav") -> bytes:
    """Decode WAV (pure Python) or compressed audio (optional ffmpeg) to 16 kHz mono int16 PCM."""
    if not raw:
        return b""

    # Fast zero-dependency path for RIFF WAV uploads
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        pcm, _rate = wav_bytes_to_pcm(raw, target_sample_rate=16000)
        return pcm

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "Only uncompressed WAV is supported without ffmpeg installed; "
            f"install ffmpeg to decode {filename!r}."
        )

    suffix = Path(filename or "audio.wav").suffix or ".wav"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                tmp_path,
                "-f",
                "s16le",
                "-ac",
                "1",
                "-ar",
                "16000",
                "pipe:1",
            ],
            capture_output=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or b"").decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"ffmpeg decode failed: {err}")
        return proc.stdout
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


_FFMPEG_FORMAT_ARGS: dict[str, tuple[list[str], str]] = {
    "mp3": (["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"], "audio/mpeg"),
    "opus": (["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"], "audio/ogg"),
    "ogg": (["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"], "audio/ogg"),
    "flac": (["-c:a", "flac", "-f", "flac"], "audio/flac"),
    "aac": (["-c:a", "aac", "-b:a", "128k", "-f", "adts"], "audio/aac"),
}


def encode_pcm_for_http(
    pcm_int16: bytes,
    sample_rate: int,
    response_format: str,
) -> tuple[bytes, str]:
    """Encode raw int16 mono PCM into requested OpenAI response_format.

    ``pcm`` and ``wav`` work with zero external binaries; ``mp3``/``opus``/``flac``/``aac``
    use ``ffmpeg`` when available.
    """
    fmt = (response_format or "wav").lower().strip()
    if fmt == "pcm":
        return pcm_int16, f"audio/pcm; rate={sample_rate}"
    if fmt == "wav":
        return pcm_to_wav_bytes(pcm_int16, sample_rate=sample_rate), "audio/wav"

    spec = _FFMPEG_FORMAT_ARGS.get(fmt)
    if spec is None:
        return pcm_to_wav_bytes(pcm_int16, sample_rate=sample_rate), "audio/wav"

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"ffmpeg is required to encode TTS output as {fmt!r} (use 'wav' or 'pcm' without ffmpeg)"
        )

    codec_args, mime = spec
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        *codec_args,
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=pcm_int16, capture_output=True, timeout=60, check=False)
    if proc.returncode != 0 or not proc.stdout:
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"ffmpeg failed encoding {fmt}: {stderr}")
    return proc.stdout, mime
