import threading
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from TTS.api import TTS

from backend.core.logger import logger
from backend.core.settings import TTS_MODEL_NAME
from backend.core.settings import runtime_config

tts_model = None

# One lock for every use of an XTTS model. FastAPI runs sync endpoints on a
# thread pool, so without it two requests could load the model twice or run
# inference on the same model (and the same GPU) at once. Synthesis requests
# are therefore served one at a time. Re-entrant so a holder can load.
_model_lock = threading.RLock()

# Cache for the most recently used fine-tuned Voice Profile model, keyed by
# checkpoint path + modification time (a retrain or resume invalidates it).
_profile_model = None
_profile_config = None
_profile_key: tuple | None = None


# ── Synthesis tuning parameters ───────────────────────────────────────────
# These control pace and delivery. XTTS does NOT copy speaking rate from the
# reference clip — rhythm is generated each call and governed by these knobs:
#
#   speed              0.5–2.0  global time-stretch. <1 slows, >1 speeds up.
#   temperature        0.1–1.0  delivery variation. Low = flat/robotic/even,
#                               high = natural rhythm but glitch risk.
#   length_penalty     >0       higher = terser/clipped, lower = drawn out.
#   repetition_penalty 1.0–15.0 stops repeated syllables/vowels. XTTS needs
#                               a high value (default 5.0 here).
#
# Defaults are tuned to feel natural without glitching. The "too rushed /
# too robotic" fix is usually speed≈0.92 + temperature≈0.8.
@dataclass
class SynthesisParams:
    speed: float = 1.0
    temperature: float = 0.75
    length_penalty: float = 1.0
    repetition_penalty: float = 5.0
    top_k: int = 50
    top_p: float = 0.85

    def as_kwargs(self) -> dict:
        """The subset XTTS's tts_to_file / inference accept as kwargs."""
        return {
            "speed": self.speed,
            "temperature": self.temperature,
            "length_penalty": self.length_penalty,
            "repetition_penalty": self.repetition_penalty,
            "top_k": self.top_k,
            "top_p": self.top_p,
        }


# ── XTTS token-limit helpers ──────────────────────────────────────────────
# XTTS's GPT core has a hard 400-token limit per call. We pre-split long
# text into safe chunks, synthesise each, and concatenate the wavs so the
# user can generate arbitrarily long speech without hitting the limit.
#
# Why pre-split rather than rely on tts_to_file's built-in split_sentences?
# tts_to_file passes split_sentences=True but the 400-token check fires
# *before* the split, on the full text. Pre-splitting at our layer is the
# only way to avoid the RuntimeError on long inputs.
#
# split_sentence's `text_split_length` is in characters, not tokens.
# ~7 chars/token for English → 380 tokens ≈ 2,660 chars.
# We use 1,400 chars — conservative enough to cover CJK/Devanagari which
# pack more meaning per char and therefore more tokens per char.
_SPLIT_CHAR_LIMIT = 1_400   # chars per chunk fed to split_sentence
_TOKEN_LIMIT = 380           # hard ceiling checked after sentence split


def _get_vocab_path() -> str | None:
    """Find the XTTS vocab.json downloaded alongside the model (no network)."""
    from backend.core.settings import get_xtts_model_dir

    vocab = get_xtts_model_dir() / "vocab.json"
    return str(vocab) if vocab.exists() else None


_tokenizer = None
_tokenizer_lock = threading.Lock()


def _get_tokenizer():
    """Build the XTTS tokenizer once and reuse it; None until vocab exists."""
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer
    with _tokenizer_lock:
        if _tokenizer is None:
            vocab = _get_vocab_path()
            if vocab is None:
                return None
            from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer
            _tokenizer = VoiceBpeTokenizer(vocab_file=vocab)
    return _tokenizer


def _split_text(text: str, language: str) -> list[str]:
    """
    Split `text` into chunks each under _TOKEN_LIMIT XTTS tokens.

    Strategy:
      1. Use XTTS's own sentence-aware split_sentence (spacy sentencizer)
         with _SPLIT_CHAR_LIMIT chars per group. This handles typical prose.
      2. For any chunk still over the token limit (long run-on sentences),
         fall back to splitting at clause markers (;, ,) then words.

    Returns a list of non-empty strings, each safe to pass to tts_to_file.
    """
    try:
        from TTS.tts.layers.xtts.tokenizer import split_sentence

        tokenizer = _get_tokenizer()

        def _token_count(s: str) -> int:
            if tokenizer is None:
                # Rough estimate: 1 token ≈ 4 chars
                return len(s) // 4
            try:
                return len(tokenizer.encode(s, language))
            except Exception:
                return len(s) // 4

        # Step 1: sentence-level split
        try:
            sentences = split_sentence(text, language, _SPLIT_CHAR_LIMIT)
        except Exception:
            import re
            sentences = re.split(r"(?<=[.?!।])\s+", text)

        sentences = [s.strip() for s in sentences if s.strip()]

        # Step 2: sub-chunk any sentence that's still over the token limit
        final_chunks: list[str] = []
        for sentence in sentences:
            if _token_count(sentence) <= _TOKEN_LIMIT:
                final_chunks.append(sentence)
                continue

            # Try clause markers in order of preference
            sub_chunks: list[str] = [sentence]
            for sep in (";", "،", ",", " "):
                new_sub: list[str] = []
                for chunk in sub_chunks:
                    if _token_count(chunk) <= _TOKEN_LIMIT:
                        new_sub.append(chunk)
                        continue
                    parts = chunk.split(sep)
                    current = ""
                    for part in parts:
                        candidate = (current + sep + part).strip() if current else part.strip()
                        if _token_count(candidate) <= _TOKEN_LIMIT:
                            current = candidate
                        else:
                            if current:
                                new_sub.append(current)
                            current = part.strip()
                    if current:
                        new_sub.append(current)
                sub_chunks = new_sub
                if all(_token_count(c) <= _TOKEN_LIMIT for c in sub_chunks):
                    break

            final_chunks.extend(c for c in sub_chunks if c)

        return final_chunks or [text]

    except Exception as e:
        logger.warning(f"_split_text: split failed ({e}), returning original text")
        return [text]


# ── Chunk joining ─────────────────────────────────────────────────────────
# Raw np.concatenate of per-chunk wavs produces audible clicks at the seams
# (waveforms rarely meet at a zero crossing) and unnatural pacing (XTTS pads
# chunk edges with variable amounts of silence). Instead we trim each chunk's
# edge silence, apply a short fade at the joined edges, and insert a fixed
# pause so multi-chunk output paces like natural sentence breaks.
_CHUNK_GAP_S = 0.15    # silence inserted between chunks (sentence-break pause)
_EDGE_FADE_S = 0.02    # linear fade at each joined edge — kills click artifacts
_EDGE_TRIM_DB = 45.0   # threshold below peak for edge-silence trimming
                       # (conservative: only cuts true dead air, not breaths)


def _join_segments(segments: list[np.ndarray], sr: int) -> np.ndarray:
    """
    Join synthesized chunks into one waveform with clean seams.

    Per segment: trim leading/trailing silence, fade the edges in/out.
    Between segments: a fixed _CHUNK_GAP_S pause.
    """
    import librosa

    fade_len = int(_EDGE_FADE_S * sr)
    gap = np.zeros(int(_CHUNK_GAP_S * sr), dtype=np.float32)

    cleaned: list[np.ndarray] = []
    for seg in segments:
        seg = np.array(seg, dtype=np.float32)  # own the memory before in-place fades
        if seg.size == 0:
            continue
        trimmed, _ = librosa.effects.trim(seg, top_db=_EDGE_TRIM_DB)
        if trimmed.size:
            seg = np.array(trimmed)
        n = min(fade_len, seg.size // 2)
        if n > 0:
            ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
            seg[:n] *= ramp
            seg[-n:] *= ramp[::-1]
        cleaned.append(seg)

    if not cleaned:
        return np.zeros(0, dtype=np.float32)
    if len(cleaned) == 1:
        return cleaned[0]

    joined: list[np.ndarray] = [cleaned[0]]
    for seg in cleaned[1:]:
        joined.append(gap)
        joined.append(seg)
    return np.concatenate(joined)


def _synth_chunks(
    model,
    chunks: list[str],
    output_file: Path,
    *,
    speaker_wav: str | list[str] | None = None,
    speaker: str | None = None,
    language: str = "en",
    params: SynthesisParams | None = None,
) -> None:
    """
    Synthesise one or more text chunks and write the result to output_file.
    Single chunks are written directly; multiple chunks are joined with
    edge trimming, fades, and a natural inter-chunk pause.
    `speaker_wav` may be a list of reference clips — XTTS averages the
    speaker embedding across them, which stabilises the cloned identity.
    `params` carries speed / temperature / penalties; defaults if None.
    """
    tuning = (params or SynthesisParams()).as_kwargs()

    if len(chunks) == 1:
        model.tts_to_file(
            text=chunks[0],
            speaker_wav=speaker_wav,
            speaker=speaker,
            language=language,
            file_path=str(output_file),
            split_sentences=False,   # we already split
            **tuning,
        )
        return

    import tempfile
    segments = []
    sr = None
    with tempfile.TemporaryDirectory() as tmp:
        for i, chunk in enumerate(chunks):
            tmp_path = Path(tmp) / f"chunk_{i:03d}.wav"
            model.tts_to_file(
                text=chunk,
                speaker_wav=speaker_wav,
                speaker=speaker,
                language=language,
                file_path=str(tmp_path),
                split_sentences=False,
                **tuning,
            )
            audio, file_sr = sf.read(str(tmp_path))
            segments.append(audio)
            if sr is None:
                sr = file_sr

    combined = _join_segments(segments, sr)
    sf.write(str(output_file), combined, sr)


def get_available_speakers(tts: TTS) -> list[str]:
    """Extract available speakers from the TTS model."""
    if getattr(tts, "speakers", None):
        return list(tts.speakers)

    speaker_manager = getattr(
        getattr(tts.synthesizer, "tts_model", None),
        "speaker_manager",
        None
    )
    if speaker_manager is None:
        return []

    names = getattr(speaker_manager, "name_to_id", None)
    if names is None:
        return []

    return list(names)


def get_available_languages(tts: TTS) -> list[str]:
    """Extract available languages from the TTS model."""
    return list(getattr(tts, "languages", []) or [])


def load_model() -> TTS:
    """
    Load the TTS model singleton.

    A note on low-VRAM mode: we used to call `.half()` here on the
    assumption that fp16 weights would help on small GPUs. It doesn't —
    XTTS's audio pipeline (speaker encoder, dvae, HiFi-GAN decoder) feeds
    fp32 tensors into the model, and a fp16-weight / fp32-input mismatch
    raises at the first matmul. Inference fits in ~2 GB of VRAM on stock
    fp32, well inside a GTX 1650's 4 GB. We let the training pipeline
    handle mixed precision (see training_config.py) where it actually
    matters.
    """
    global tts_model

    if tts_model is None:
        with _model_lock:
            if tts_model is None:
                device = "cuda" if runtime_config.cuda_available else "cpu"
                logger.info(f"Loading TTS model on device: {device}")
                tts_model = TTS(model_name=TTS_MODEL_NAME).to(device)
                logger.info("TTS model loaded successfully")

    return tts_model


def generate_speech(
    text: str,
    output_path: str,
    speaker_wav: str | list[str] | None = None,
    speaker: str | None = None,
    language: str = "en",
    params: SynthesisParams | None = None,
) -> str:
    """
    Generate speech from text using XTTS v2.

    Two modes:
      - Voice cloning:   pass speaker_wav= (path to reference .wav) — primary product path
      - Built-in voice:  pass speaker= (named voice from base model) — testing/fallback only

    Args:
        text:         Input text to synthesize.
        output_path:  Path to save the output .wav file.
        speaker_wav:  Reference audio for voice cloning (preferred). May be a
                      single path or a list of paths — multiple references
                      average the speaker embedding and give a more stable,
                      more accurate clone.
        speaker:      Built-in speaker name (fallback when no reference audio).
        language:     BCP-47 language code, defaults to 'en'.
        params:       Synthesis tuning (speed, temperature, penalties).
                      Defaults to SynthesisParams() if None.

    Returns:
        Absolute path to the generated .wav file.

    Raises:
        ValueError: If synthesis fails for any reason.
    """
    params = params or SynthesisParams()
    try:
        model = load_model()

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # App-layer text normalization before XTTS tokenization.
        # Handles what the tokenizer doesn't: Indic number expansion,
        # Latin-word transliteration for Hindi/Indic text, NFC normalization.
        # Returns None for English and unsupported languages (no-op).
        from backend.audio.text_cleaners import get_cleaners
        cleaner = get_cleaners(language)
        if cleaner:
            original = text
            text = cleaner(text)
            if text != original:
                logger.info(
                    f"Text normalized for lang={language}: "
                    f"{original!r} → {text!r}"
                )

        if speaker_wav:
            # Primary path — voice cloning
            refs = [speaker_wav] if isinstance(speaker_wav, str) else list(speaker_wav)
            for r in refs:
                if not Path(r).exists():
                    raise ValueError(f"Reference audio not found: {r}")

            chunks = _split_text(text, language)
            logger.info(
                f"Voice cloning from {len(refs)} reference clip(s): "
                f"{', '.join(Path(r).name for r in refs)} "
                f"({len(chunks)} chunk{'s' if len(chunks) != 1 else ''})"
            )
            with _model_lock:
                _synth_chunks(
                    model, chunks, output_file,
                    speaker_wav=[str(Path(r)) for r in refs],
                    language=language,
                    params=params,
                )

        else:
            # Fallback path — built-in speaker (useful for M0 smoke tests)
            available_speakers = get_available_speakers(model)
            selected = speaker or (available_speakers[0] if available_speakers else None)

            if selected:
                logger.info(f"Using built-in speaker: {selected}")
            else:
                logger.warning("No speaker_wav and no built-in speakers found — attempting bare synthesis")

            available_languages = get_available_languages(model)
            selected_language = language if language in available_languages else (
                available_languages[0] if available_languages else language
            )

            chunks = _split_text(text, selected_language)
            logger.info(f"Built-in speaker synthesis: {len(chunks)} chunk(s)")
            with _model_lock:
                _synth_chunks(
                    model, chunks, output_file,
                    speaker=selected,
                    language=selected_language,
                    params=params,
                )

        logger.info(f"Speech generated successfully: {output_file}")
        return str(output_file.resolve())

    except ValueError:
        raise
    except Exception as e:
        logger.error(f"Speech generation failed: {e}")
        raise ValueError(f"Failed to generate speech: {e}") from e


def cleaned_text(text: str, language: str) -> str:
    """Apply the language's app-layer text normalization, if it has one."""
    from backend.audio.text_cleaners import get_cleaners

    cleaner = get_cleaners(language)
    return cleaner(text) if cleaner else text


def _load_profile_model(checkpoint_path: str, config_path: str):
    """
    Return (model, config) for a fine-tuned checkpoint, loading it only when
    it isn't already the cached one. Loading XTTS from disk takes seconds and
    ~2 GB of memory, so doing it per request was both slow and wasteful.

    Only one Voice Profile model is kept: switching to another checkpoint
    releases the previous one first. Call with _model_lock held.
    """
    global _profile_model, _profile_config, _profile_key

    ckpt = Path(checkpoint_path).resolve()
    key = (str(ckpt), ckpt.stat().st_mtime_ns, str(Path(config_path).resolve()))
    if _profile_model is not None and _profile_key == key:
        return _profile_model, _profile_config

    # Drop the old model before loading the new one so both never sit in
    # (GPU) memory together.
    _profile_model = _profile_config = _profile_key = None
    _free_cuda_cache()

    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(config_path)

    device = "cuda" if runtime_config.cuda_available else "cpu"
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_path=str(ckpt), eval=True)
    model.to(device)
    logger.info(f"Voice Profile model loaded on {device}: {ckpt.name}")

    _profile_model, _profile_config, _profile_key = model, config, key
    return model, config


def _free_cuda_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def generate_speech_from_checkpoint(
    text: str,
    output_path: str,
    checkpoint_path: str,
    config_path: str,
    speaker_wav: str | list[str],
    language: str = "en",
    params: SynthesisParams | None = None,
) -> str:
    """
    Generate speech using a fine-tuned Voice Profile checkpoint.

    Loads XTTS from the fine-tuned weights rather than the base model.
    Does NOT reuse the `tts_model` singleton — fine-tuned weights are
    a different model variant and must be loaded separately.

    Args:
        text:            Input text to synthesise.
        output_path:     Path to save the output .wav.
        checkpoint_path: Path to best_model.pth (or any checkpoint .pth).
        config_path:     Path to config.json in the same run directory.
        speaker_wav:     Reference clip(s) for speaker conditioning — a path
                         or list of paths (multiple refs stabilise identity).
        language:        BCP-47 language code.

    Returns:
        Absolute path to the generated .wav file.

    Raises:
        ValueError: on any synthesis failure.
    """
    try:
        from pathlib import Path as _Path
        refs = [speaker_wav] if isinstance(speaker_wav, str) else list(speaker_wav)
        for r in refs:
            if not _Path(r).exists():
                raise ValueError(f"Reference audio not found: {r}")

        out = _Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        params = params or SynthesisParams()
        chunks = _split_text(cleaned_text(text, language), language)

        with _model_lock:
            model, config = _load_profile_model(checkpoint_path, config_path)

            logger.info(
                f"Voice Profile synthesis: checkpoint={_Path(checkpoint_path).name}, "
                f"refs={', '.join(_Path(r).name for r in refs)}"
            )

            # Compute conditioning latents from the reference clip(s). Use the
            # run config's conditioning settings — the method's own defaults
            # (gpt_cond_len=6) condition on far less audio than the config
            # (12 s+) and audibly weaken the cloned identity.
            gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
                audio_path=[str(r) for r in refs],
                gpt_cond_len=getattr(config, "gpt_cond_len", 12),
                gpt_cond_chunk_len=getattr(config, "gpt_cond_chunk_len", 4),
                max_ref_length=getattr(config, "max_ref_len", 10),
                sound_norm_refs=getattr(config, "sound_norm_refs", False),
            )

            # Inference — chunked, same as the base-model path, so long text
            # doesn't blow past XTTS's 400-token-per-call limit.
            segments = []
            for chunk in chunks:
                out_dict = model.inference(
                    text=chunk,
                    language=language,
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    temperature=params.temperature,
                    length_penalty=params.length_penalty,
                    repetition_penalty=params.repetition_penalty,
                    top_k=params.top_k,
                    top_p=params.top_p,
                    speed=params.speed,
                )
                wav = out_dict.get("wav")
                if wav is None:
                    wav = out_dict.get("audio")
                if wav is None:
                    raise ValueError("Model returned no audio data.")
                if hasattr(wav, "detach"):  # torch tensor → numpy
                    wav = wav.detach().cpu().numpy()
                segments.append(np.asarray(wav, dtype=np.float32))

        sample_rate = config.audio.output_sample_rate
        combined = _join_segments(segments, sample_rate)
        if combined.size == 0:
            raise ValueError("Model returned no audio data.")
        sf.write(str(out), combined, sample_rate)

        logger.info(f"Voice Profile speech generated: {out}")
        return str(out.resolve())

    except ValueError:
        raise
    except Exception as e:
        logger.error(f"Voice Profile speech generation failed: {e}")
        raise ValueError(f"Failed to generate speech from checkpoint: {e}") from e
