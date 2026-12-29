"""Unit tests for ClauseChunker (think strip, Indic danda, dual-stage), UtteranceVAD, BargeInDetector,
and matches_command_phrase.
"""

from __future__ import annotations

import pytest

from conftest import make_silence_pcm_int16, make_sine_pcm_int16
from hermes_sarvam.chunker import ClauseChunker, clean_text_for_speech, has_speakable_text
from hermes_sarvam.vad import (
    BargeInDetector,
    UtteranceVAD,
    matches_command_phrase,
    normalize_spoken_command,
)


def test_clause_chunker_strips_think_blocks_across_deltas() -> None:
    chunker = ClauseChunker(first_clause_min_chars=12, sentence_min_chars=20)
    out: list[str] = []
    for delta in [
        "<thi",
        "nk>Internal private chain of thought that must never be spoken.</th",
        "ink>Namaste dost, ",
        "aaj ka mausam bahut suhana hai।",
    ]:
        out.extend(chunker.feed(delta))
    out.extend(chunker.flush())

    combined = " ".join(out)
    assert "Internal private" not in combined
    assert "<think>" not in combined
    assert "Namaste dost" in combined
    assert "suhana hai।" in combined


def test_clause_chunker_strips_unclosed_think_on_flush_and_code_fences() -> None:
    chunker = ClauseChunker(first_clause_min_chars=12)
    out = chunker.feed("Here is the summary: ```python\nprint('secret_code')\n``` Done!<think>dangling")
    out.extend(chunker.flush())
    joined = " ".join(out)
    assert "secret_code" not in joined
    assert "dangling" not in joined
    assert "Here is the summary:" in joined
    assert "Done!" in joined


def test_clause_chunker_splits_on_indic_danda_and_dual_stage_rules() -> None:
    chunker = ClauseChunker(
        first_clause_min_chars=18,
        first_clause_max_chars=90,
        sentence_min_chars=30,
        sentence_max_chars=180,
    )

    # Stage 0: flushes aggressively on a comma once >= first_clause_min_chars
    c1 = chunker.feed("Namaste Bengaluru, ")
    assert c1 == ["Namaste Bengaluru,"]

    # Stage 1+: comma alone should NOT flush while under sentence_max_chars
    c2 = chunker.feed("aaj traffic thoda zyada hai, lekin weather awesome hai")
    assert c2 == []

    # Indic danda (।) + space flushes a full sentence cleanly
    c3 = chunker.feed("। Ab hum agla step dekhte hain॥ ")
    assert len(c3) >= 1
    assert c3[0].endswith("।")

    tail = chunker.flush()
    full = " ".join(c1 + c2 + c3 + tail)
    assert "Namaste Bengaluru," in full
    assert "agla step dekhte hain॥" in full


def test_clean_text_for_speech_removes_markdown() -> None:
    raw = "## Heading\n- **Bold** [Sarvam AI](https://sarvam.ai) with `inline_code`."
    cleaned = clean_text_for_speech(raw)
    assert cleaned == "Heading Bold Sarvam AI with inline_code."


def test_clean_text_for_speech_strips_urls_unmatched_stars_and_detects_speakable() -> None:
    raw = "• **Breaking:** Check https://news.google.com/rss and www.example.com for details**"
    cleaned = clean_text_for_speech(raw)
    assert "**" not in cleaned
    assert "https://" not in cleaned
    assert "www.example.com" not in cleaned
    assert "Breaking: Check" in cleaned

    assert has_speakable_text("नमस्ते") is True
    assert has_speakable_text("Hello 2026") is True
    assert has_speakable_text("... — ✨") is False
    assert has_speakable_text("   ") is False


def test_utterance_vad_preroll_confirmation_and_silence_endpointing() -> None:
    vad = UtteranceVAD(
        sample_rate=16000,
        rms_threshold=400.0,
        min_speech_ms=160.0,
        silence_ms=200.0,
        preroll_ms=100.0,
    )

    # 1. Pre-roll silence buffered
    pre_chunk = make_silence_pcm_int16(0.08, sample_rate=16000)
    utt, rms = vad.feed(pre_chunk)
    assert utt is None and rms == 0.0

    # 2. Brief spike (< min_speech_ms) followed by silence is discarded
    short_spike = make_sine_pcm_int16(0.05, sample_rate=16000, amplitude=3000)
    assert vad.feed(short_spike)[0] is None
    assert vad.feed(make_silence_pcm_int16(0.25, sample_rate=16000))[0] is None

    # 3. Confirmed speech (>= 160 ms) + trailing silence (>= 200 ms) emits utterance with pre-roll
    vad.feed(pre_chunk)
    speech_chunk = make_sine_pcm_int16(0.1, sample_rate=16000, amplitude=4000)
    assert vad.feed(speech_chunk)[0] is None
    assert vad.feed(speech_chunk)[0] is None  # 200 ms voiced -> confirmed

    final_utt, _ = vad.feed(make_silence_pcm_int16(0.22, sample_rate=16000))
    assert final_utt is not None
    # Includes pre-roll (0.08s) + speech (0.2s) + trailing silence (0.22s) = 0.50s
    assert len(final_utt) == len(pre_chunk) + 2 * len(speech_chunk) + len(
        make_silence_pcm_int16(0.22, sample_rate=16000)
    )

    # 4. force_finalize flushes buffered push-to-talk audio
    vad.feed(speech_chunk)
    forced = vad.force_finalize()
    assert forced is not None and len(forced) >= len(speech_chunk)
    assert vad.force_finalize() is None


def test_barge_in_detector_grace_period_and_sustained_energy() -> None:
    det = BargeInDetector(
        sample_rate=16000,
        rms_threshold=1400.0,
        min_ms=150.0,
        grace_ms=200.0,
    )
    loud_100ms = make_sine_pcm_int16(0.1, sample_rate=16000, amplitude=5000)
    quiet_100ms = make_silence_pcm_int16(0.1, sample_rate=16000)

    # First 200 ms inside grace period must NOT trigger barge-in
    assert det.feed(loud_100ms) is False
    assert det.feed(loud_100ms) is False

    # After grace: 100 ms loud is < 150 ms min_ms -> still False
    assert det.feed(loud_100ms) is False
    # Quiet frame decays voiced accumulator
    assert det.feed(quiet_100ms) is False
    # Next 100 ms loud brings voiced to 150 ms -> triggers True!
    assert det.feed(loud_100ms) is True

    # Reset re-enables grace period
    det.reset()
    assert det.feed(loud_100ms) is False


def test_barge_in_adaptive_echo_guard_blocks_speaker_bleed() -> None:
    det = BargeInDetector(
        sample_rate=16000,
        rms_threshold=1850.0,
        min_ms=240.0,
        grace_ms=420.0,
        adaptive_echo_guard=True,
        echo_margin=1.35,
        max_threshold=3600.0,
    )
    # Simulate steady speaker bleed (amp=2400 -> rms~1697) during the 420ms grace window
    speaker_echo = make_sine_pcm_int16(0.08, sample_rate=16000, amplitude=2400)
    quiet = make_silence_pcm_int16(0.08, sample_rate=16000)
    for _ in range(6):
        assert det.feed(speaker_echo) is False

    # Effective threshold adapts above speaker bleed (~1697 * 1.35 = ~2291), staying well below cap
    assert 2200.0 < det.effective_threshold < 2600.0

    # Continued speaker bleed + intermittent spikes must NEVER cut speech off midway
    for _ in range(12):
        assert det.feed(speaker_echo) is False
        assert det.feed(quiet) is False

    # Normal human voice speaking over speakers (amp=3800 -> rms~2687 > ~2291) interrupts in 240ms
    user_speech = make_sine_pcm_int16(0.08, sample_rate=16000, amplitude=3800)
    assert det.feed(user_speech) is False
    assert det.feed(user_speech) is False
    assert det.feed(user_speech) is True
    # Leading speech frames are preserved for VAD so first syllables aren't clipped
    assert len(det.drain_trigger_frames()) == 3


def test_barge_in_adaptive_echo_guard_caps_floor_for_loud_speakers() -> None:
    det = BargeInDetector(
        sample_rate=16000,
        rms_threshold=1850.0,
        min_ms=240.0,
        grace_ms=400.0,
        adaptive_echo_guard=True,
        echo_margin=1.35,
        max_threshold=3600.0,
    )
    very_loud_echo = make_sine_pcm_int16(0.08, sample_rate=16000, amplitude=6000)
    for _ in range(6):
        assert det.feed(very_loud_echo) is False
    assert det.effective_threshold == 3600.0


@pytest.mark.parametrize(
    ("transcript", "phrases", "expected"),
    [
        ("sleep", ["sleep", "dismiss", "bye"], True),
        ("Okay, bye!", ["sleep", "dismiss", "bye"], True),
        ("सो जाओ", ["सो जाओ", "बंद हो जाओ", "आप जा सकते हो"], True),
        ("आप जा सकते हो।", ["सो जाओ", "बंद हो जाओ", "आप जा सकते हो"], True),
        ("हाँ, ठीक है", ["हाँ", "ठीक है", "कर दो"], True),
        ("नहीं मत करो", ["नहीं", "मत करो"], True),
        (
            "I think I will go to sleep later tonight after finishing my work",
            ["sleep", "go to sleep"],
            False,
        ),
        ("What is the weather in Mumbai today?", ["sleep", "dismiss", "bye"], False),
    ],
)
def test_matches_command_phrase_english_and_indic_matras(
    transcript: str,
    phrases: list[str],
    expected: bool,
) -> None:
    assert matches_command_phrase(transcript, phrases) is expected


def test_normalize_spoken_command_preserves_devanagari_matras() -> None:
    # Ensure combining vowel signs (matras like ो, ा, ी) are NOT stripped
    assert normalize_spoken_command("बंद हो जाओ!") == "बंद हो जाओ"
    assert normalize_spoken_command("ठीक है।") == "ठीक है"
