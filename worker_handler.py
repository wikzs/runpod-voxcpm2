"""RunPod Serverless handler for openbmb/VoxCPM2.

Model weight resolution priority:
  1. Explicit VOXCPM_MODEL_DIR env var (if present with safetensors)
  2. RunPod Cached Model (HF host cache under /runpod-volume/huggingface-cache/hub/models--openbmb--VoxCPM2/snapshots/*)
  3. Global Volume (/runpod-volume/voxcpm2_model.tar or /runpod-volume/voxcpm2_model) staged to local NVMe /tmp/voxcpm2_model
  4. Online HuggingFace snapshot_download("openbmb/VoxCPM2") ONLY if HF_HUB_OFFLINE != "1"
"""

import base64
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

T_BOOT = time.time()


def _log(msg: str) -> None:
    print(f"[voxcpm2 +{time.time() - T_BOOT:.1f}s] {msg}", flush=True)


def _cpu_limit() -> int:
    visible = len(os.sched_getaffinity(0))
    try:
        q, p = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if q != "max" and int(q) > 0:
            return max(1, min(visible, int(q) // int(p)))
    except Exception:
        pass
    return visible


_CPUS = _cpu_limit()
for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_v] = str(_CPUS)

_log(f"Importing torch/voxcpm (cpus={_CPUS})...")
import numpy as np
import runpod
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from voxcpm import VoxCPM

torch.set_num_threads(_CPUS)
if not torch.cuda.is_available():
    _log("FATAL: CUDA is not available on GPU worker")
    sys.exit(1)
GPU_NAME = torch.cuda.get_device_name(0)
_log(f"CUDA ready on {GPU_NAME}")

VOL_ROOT = Path("/runpod-volume")
HF_CACHE_HUB = Path(os.environ.get("HF_HUB_CACHE", "/runpod-volume/huggingface-cache/hub"))
VOL_MODEL_DIR = VOL_ROOT / "voxcpm2_model"
VOL_MODEL_TAR = VOL_ROOT / "voxcpm2_model.tar"
LOCAL_MODEL_DIR = Path("/tmp/voxcpm2_model")


def _has_weights(d: Path) -> bool:
    return d.is_dir() and (
        (d / "model.safetensors").is_file() or any(d.glob("*.safetensors"))
    )


def _find_runpod_cached_model() -> Path | None:
    """Locate RunPod host-cached HF snapshot for openbmb/VoxCPM2."""
    snap_root = HF_CACHE_HUB / "models--openbmb--VoxCPM2" / "snapshots"
    if not snap_root.is_dir():
        return None
    for cand in sorted(snap_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if _has_weights(cand):
            return cand
    return None


def _resolve_model_dir() -> tuple[str, str]:
    # 0. Explicit override
    env_dir = os.environ.get("VOXCPM_MODEL_DIR", "").strip()
    if env_dir and _has_weights(Path(env_dir)):
        return env_dir, "env_model_dir"

    # 1. RunPod Cached Model (host-side HF cache — fastest, zero FUSE copy)
    cached_snap = _find_runpod_cached_model()
    if cached_snap is not None:
        _log(f"RunPod Cached Model HIT: {cached_snap}")
        return str(cached_snap), "runpod_cached_model"

    # 2. Already staged on local NVMe
    if _has_weights(LOCAL_MODEL_DIR):
        return str(LOCAL_MODEL_DIR), "local_nvme_warm"

    # 3. Existing Global Volume staged sequentially to local NVMe (never mmap over FUSE)
    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if VOL_MODEL_TAR.is_file() and VOL_MODEL_TAR.stat().st_size > 100_000_000:
        _log(f"Staging {VOL_MODEL_TAR} to local NVMe...")
        t0 = time.time()
        subprocess.run(
            ["timeout", "240", "tar", "-xf", str(VOL_MODEL_TAR), "-C", str(LOCAL_MODEL_DIR)],
            check=True,
        )
        if _has_weights(LOCAL_MODEL_DIR):
            _log(f"Staged model tar in {time.time() - t0:.1f}s")
            return str(LOCAL_MODEL_DIR), "global_tar_hit"

    if (VOL_MODEL_DIR / ".cache_ready").is_file() and _has_weights(VOL_MODEL_DIR):
        _log(f"Staging {VOL_MODEL_DIR} to local NVMe...")
        t0 = time.time()
        subprocess.run(
            ["timeout", "240", "cp", "-r", f"{VOL_MODEL_DIR}/.", str(LOCAL_MODEL_DIR)],
            check=True,
        )
        _log(f"Staged Global Volume dir in {time.time() - t0:.1f}s")
        return str(LOCAL_MODEL_DIR), "global_dir_hit"

    # 4. Online HF download fallback (blocked if HF_HUB_OFFLINE=1)
    if os.environ.get("HF_HUB_OFFLINE", "0") == "1":
        _log("FATAL: No cached weights found and HF_HUB_OFFLINE=1; exiting fast.")
        sys.exit(1)

    _log("Cache MISS; downloading openbmb/VoxCPM2 from HuggingFace to local NVMe...")
    t0 = time.time()
    snapshot_download("openbmb/VoxCPM2", local_dir=str(LOCAL_MODEL_DIR))
    _log(f"Downloaded openbmb/VoxCPM2 in {time.time() - t0:.1f}s")
    return str(LOCAL_MODEL_DIR), "hf_download"


T_LOAD = time.time()
LOAD_DIR, CACHE_SOURCE = _resolve_model_dir()
CACHE_HIT = CACHE_SOURCE != "hf_download"

# Force offline local-only load once weights are resolved on disk
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_log(f"Loading VoxCPM2 from {LOAD_DIR} (source={CACHE_SOURCE})...")
MODEL = VoxCPM.from_pretrained(LOAD_DIR, load_denoiser=False)
SR = int(MODEL.tts_model.sample_rate)
MODEL_LOAD_SEC = round(time.time() - T_LOAD, 2)
TOTAL_BOOT_SEC = round(time.time() - T_BOOT, 2)
_log(f"READY in {TOTAL_BOOT_SEC}s (model_load={MODEL_LOAD_SEC}s, sr={SR}, source={CACHE_SOURCE})")


def _encode_wav_pcm16(arr: np.ndarray, sr: int) -> bytes:
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    arr = np.clip(arr, -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def handler(job):
    inp = job.get("input") or {}
    mode = inp.get("mode", "design_continue")
    cfg_value = float(inp.get("cfg_value", 2.0))
    steps = int(inp.get("inference_timesteps", 10))
    pause_sec = float(inp.get("pause_sec", 0.65))
    t_start = time.time()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        if mode == "design_continue":
            prompt = inp.get("prompt", "")
            hook_text = inp["hook_text"]
            continuation_texts = inp.get("continuation_texts", [])

            wav_hook = MODEL.generate(
                text=f"{prompt}{hook_text}",
                cfg_value=cfg_value,
                inference_timesteps=steps,
            )
            wav_hook = np.asarray(wav_hook, dtype=np.float32).squeeze()
            ref_path = tmp_dir / "ref.wav"
            sf.write(str(ref_path), wav_hook, SR, subtype="PCM_16")

            chunks = [wav_hook]
            pause = np.zeros(int(SR * pause_sec), dtype=np.float32)

            for seg in continuation_texts:
                w_seg = MODEL.generate(
                    text=seg,
                    prompt_wav_path=str(ref_path),
                    prompt_text=hook_text,
                    reference_wav_path=str(ref_path),
                    cfg_value=cfg_value,
                    inference_timesteps=steps,
                )
                chunks.append(pause)
                chunks.append(np.asarray(w_seg, dtype=np.float32).squeeze())

            full_wav = np.concatenate(chunks)
            full_bytes = _encode_wav_pcm16(full_wav, SR)
            ref_16k = wav_hook[::3] if SR == 48000 else wav_hook
            ref_sr = 16000 if SR == 48000 else SR
            ref_bytes = _encode_wav_pcm16(ref_16k, ref_sr)

            full_b64 = base64.b64encode(full_bytes).decode("ascii")
            ref_b64 = base64.b64encode(ref_bytes).decode("ascii")
            out = {
                "gpu": GPU_NAME,
                "cache_hit": CACHE_HIT,
                "cache_source": CACHE_SOURCE,
                "model_load_sec": MODEL_LOAD_SEC,
                "boot_sec": TOTAL_BOOT_SEC,
                "sample_rate": SR,
                "duration_hook_sec": round(len(wav_hook) / SR, 2),
                "duration_full_sec": round(len(full_wav) / SR, 2),
                "gen_sec": round(time.time() - t_start, 2),
                "audio_wav_b64": full_b64,
            }
            if len(full_b64) + len(ref_b64) < 8_500_000:
                out["ref_wav_16k_b64"] = ref_b64
                out["ref_sample_rate"] = ref_sr
            return out

        elif mode == "clone":
            ref_b64 = inp["reference_wav_b64"]
            prompt_text = inp.get("prompt_text")
            style_prefix = inp.get("style_prefix", "")
            segments = inp["segments"]

            ref_path = tmp_dir / "ref_in.wav"
            ref_path.write_bytes(base64.b64decode(ref_b64))
            pause = np.zeros(int(SR * pause_sec), dtype=np.float32)

            chunks = []
            for idx, seg in enumerate(segments):
                kwargs = dict(
                    text=f"{style_prefix}{seg}",
                    reference_wav_path=str(ref_path),
                    cfg_value=cfg_value,
                    inference_timesteps=steps,
                )
                if prompt_text and not style_prefix:
                    kwargs["prompt_wav_path"] = str(ref_path)
                    kwargs["prompt_text"] = prompt_text
                w_seg = MODEL.generate(**kwargs)
                if idx > 0:
                    chunks.append(pause)
                chunks.append(np.asarray(w_seg, dtype=np.float32).squeeze())

            full_wav = np.concatenate(chunks)
            full_bytes = _encode_wav_pcm16(full_wav, SR)
            return {
                "gpu": GPU_NAME,
                "cache_hit": CACHE_HIT,
                "cache_source": CACHE_SOURCE,
                "model_load_sec": MODEL_LOAD_SEC,
                "boot_sec": TOTAL_BOOT_SEC,
                "sample_rate": SR,
                "duration_full_sec": round(len(full_wav) / SR, 2),
                "gen_sec": round(time.time() - t_start, 2),
                "audio_wav_b64": base64.b64encode(full_bytes).decode("ascii"),
            }
        else:
            raise ValueError(f"Unknown mode: {mode}")


runpod.serverless.start({"handler": handler})
