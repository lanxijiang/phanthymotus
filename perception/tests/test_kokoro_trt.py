"""
tests/test_kokoro_trt.py — the phanthyvoice-multi and phanthyvoice-zh-en engines.

What a host without TensorRT can check: the card wiring (each engine's language
and voicepack apply without a reload), the archive table, the host-side harmonic
source, and the adapter's text handling around a fake runtime and frontend. The
plans themselves are exercised on Orin 5 and Orin 6; see the PR.

Run: python -m pytest perception/tests -q
"""

from __future__ import annotations

import numpy as np
import pytest

from vision_stubs import _FakeExecutor  # noqa: F401

import plugins.tts as tts  # noqa: E402
from plugins import kokoro_trt  # noqa: E402
from utils import model_downloader  # noqa: E402

TRT_ENGINES = list(tts.KOKORO_TRT_ENGINES)


# ── card wiring ───────────────────────────────────────────────────────────────

def test_both_engines_are_selectable_and_declare_their_languages():
    props = tts.TOOLS[0]["configSchema"]["properties"]
    for engine in TRT_ENGINES:
        assert engine in props["tts_engine"]["enum"]
        assert engine in tts.TTS_ENGINES
    assert tts.ENGINE_LANGUAGES["phanthyvoice-zh-en"] == ("zh", "en", "yue")
    assert set(tts.ENGINE_LANGUAGES["phanthyvoice-multi"]) == {
        "zh", "en", "ja", "ru", "de", "fr", "es", "th"}


def test_each_engine_shows_only_its_own_languages_and_voicepacks():
    props = tts.TOOLS[0]["configSchema"]["properties"]
    for engine, spec in tts.KOKORO_TRT_ENGINES.items():
        language, voicepack = props[spec["prefix"] + "_language"], props[spec["prefix"] + "_voicepack"]
        assert language["enum"] == ["auto", *spec["languages"]]
        assert language["title"] == props["tts_language"]["title"] == "Pronunciation language"
        assert voicepack["enum"] == list(spec["voicepacks"])
        assert voicepack["default"] == next(iter(spec["voicepacks"]))
        assert len(set(spec["voicepacks"].values())) == len(spec["voicepacks"]), \
            "two labels for one voicepack"
        for field in (language, voicepack):
            assert field["x-show-when"] == {"tts_engine": engine}
        assert {spec["prefix"] + "_language", spec["prefix"] + "_voicepack"} <= set(tts.SHARED_CONFIG_KEYS), \
            "a switch would drop the selection"
    assert props["phanthyvoice_language"]["enum"] == ["auto", "zh", "en", "yue"]
    # A voicepack is the voice; a second voice selector on the card would only conflict.
    assert props["speaker_id"]["x-hide-when"] == {"tts_engine": TRT_ENGINES}
    assert "phanthyvoice-multi" not in props["device"]["x-show-when"]["tts_engine"]


class _Recorder:
    builds = 0

    def __init__(self, cfg):
        type(self).builds += 1
        self.cfg, self.languages, self.voicepacks = dict(cfg), [], []

    def synthesize(self, text):
        return b"\x00" * 3200

    def synthesize_stream(self, text):
        yield b"\x00" * 3200

    def warmup(self):
        return 3200

    def set_speed(self, speed):
        pass

    def set_language(self, language):
        self.languages.append(language)

    def set_voicepack(self, voicepack):
        self.voicepacks.append(voicepack)


@pytest.fixture
def _female(monkeypatch):
    _Recorder.builds = 0
    holder = {}

    def build(cfg, on_status=None):
        holder["adapter"] = _Recorder(cfg)
        return holder["adapter"]

    monkeypatch.setattr(tts, "_build_tts_adapter", build)
    plugin = tts.SherpaOnnxTTSPlugin({"engine": "phanthyvoice-zh-en", "speed": 1.0}, _FakeExecutor())
    return plugin, holder


def test_voicepack_and_language_apply_to_the_resident_model(_female):
    plugin, holder = _female
    result = plugin.dispatch("tts", {"action": "config", "phanthyvoice_voicepack": "明朗元气-女声",
                                     "phanthyvoice_language": "zh", "tts_language": "en-us",
                                     "phanthyvoice_multi_language": "de",
                                     "phanthyvoice_multi_voicepack": "Bright & Friendly - Male"})
    assert result["rebuilt"] is False and _Recorder.builds == 1
    assert holder["adapter"].voicepacks == ["明朗元气-女声"], "another engine's field leaked in"
    assert holder["adapter"].languages == ["zh"], "kokoro-multi's tts_language leaked in"


def test_a_voicepack_chosen_earlier_survives_a_rebuild(_female):
    plugin, holder = _female
    plugin.dispatch("tts", {"action": "config", "phanthyvoice_voicepack": "温暖柔和-女声"})
    plugin.dispatch("tts", {"action": "config", "model_dir": "/models/elsewhere"})
    assert _Recorder.builds == 2
    assert holder["adapter"].cfg["phanthyvoice_voicepack"] == "温暖柔和-女声"


def test_every_engine_has_a_pinned_archive_per_supported_platform_line():
    archives = model_downloader.KOKORO_TRT_ARCHIVES
    assert set(archives) == set(TRT_ENGINES)
    assert set(archives["phanthyvoice-multi"]) == {"jp61", "jp511", "dos70"}
    assert set(archives["phanthyvoice-zh-en"]) == {"jp61", "jp511", "dos70"}
    for family in archives.values():
        for entry in family.values():
            assert entry["size"] > 0 and len(entry["sha256"]) == 64


def test_the_lexicon_is_pinned_on_its_own_with_its_version_in_the_name():
    # Separate from the archives: they are ~320 MB each and the lexicon changes weekly.
    (name, entry), = model_downloader.KOKORO_TRT_LEXICON.items()
    assert name.startswith("frontend_lexicon-v") and name.endswith(".json")
    assert entry["size"] > 0 and len(entry["sha256"]) == 64


def test_the_lexicon_lands_beside_the_release_never_inside_it(monkeypatch, tmp_path):
    calls = []

    def bundle(name, target, base, files, progress_cb=None):
        calls.append((target, base, files))
        return {f: f"{target}/{f}" for f in files}

    monkeypatch.setattr(model_downloader, "require_models_subpath", lambda path: path)
    monkeypatch.setattr(model_downloader, "ensure_verified_bundle", bundle)
    path = model_downloader.ensure_kokoro_trt_lexicon(str(tmp_path))
    (target, base, files), = calls
    assert target == f"{tmp_path}/lexicon", "inside <family>/ the archive's staging replace would take it"
    assert base == model_downloader.KOKORO_TRT_LEXICON_BASE
    assert files == model_downloader.KOKORO_TRT_LEXICON
    assert path == f"{tmp_path}/lexicon/{next(iter(files))}"


def test_the_engine_reads_the_pinned_lexicon_not_the_archives_copy(monkeypatch):
    seen = {}

    class _Adapter:
        def __init__(self, release, **kwargs):
            seen.update(kwargs, release=release)

    monkeypatch.setattr(kokoro_trt, "KokoroTRTAdapter", _Adapter)
    monkeypatch.setattr(model_downloader, "ensure_kokoro_trt_model",
                        lambda engine, model_dir, *a: f"{model_dir}/jp61")
    monkeypatch.setattr(model_downloader, "ensure_kokoro_trt_lexicon",
                        lambda model_dir, *a: f"{model_dir}/lexicon/frontend_lexicon-vX.json")
    tts._build_tts_adapter({"engine": "phanthyvoice-multi"})
    assert seen["release"] == "/models/phanthyvoice-multi/jp61"
    assert seen["lexicon"] == "/models/phanthyvoice-multi/lexicon/frontend_lexicon-vX.json"


def test_the_frontend_takes_the_lexicon_it_is_given_else_the_releases():
    import ast
    from pathlib import Path
    source = Path(kokoro_trt.__file__).with_name("kokoro_trt_frontend.py").read_text(encoding="utf-8")
    init = next(node for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.ClassDef) and node.name == "Frontend").body
    init = next(node for node in init if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    assert [arg.arg for arg in init.args.args] == ["self", "model_dir", "languages", "lexicon"]
    assert 'Path(lexicon) if lexicon else model_dir / "frontend_lexicon.json"' in ast.get_source_segment(source, init)


# ── ONNX Runtime backend (DRIVE OS 7) ─────────────────────────────────────────

class _Arg:
    def __init__(self, name, type="tensor(float)"):
        self.name, self.type = name, type


class _Session:
    """One stage of the ONNX release, recording what it was fed."""

    IO = {"encoder": ([_Arg("tokens", "tensor(int64)"), _Arg("style"), _Arg("speed")], ["d", "t_en", "duration"]),
          "acoustic": ([_Arg("d"), _Arg("t_en"), _Arg("indices", "tensor(int32)"), _Arg("style")], ["features", "f0"]),
          "vocoder": ([_Arg("features"), _Arg("f0"), _Arg("style")], ["audio"])}

    def __init__(self, path, options, providers):
        self.stage = __import__("os").path.basename(path).split(".")[0].split("-")[0]
        self.providers, self.feeds = providers, []
        self._inputs, self._outputs = self.IO[self.stage]

    def get_inputs(self):
        return self._inputs

    def get_providers(self):
        return self.providers

    def get_outputs(self):
        return [_Arg(name) for name in self._outputs]

    def run(self, _, feed):
        self.feeds.append(feed)
        if self.stage == "encoder":
            n = feed["tokens"].shape[1]
            return [np.zeros((1, 640, n), np.float32), np.zeros((1, 512, n), np.float32),
                    np.full(n, 2, np.int64)]
        if self.stage == "acoustic":
            f = 2 * feed["indices"].shape[0]
            return [np.zeros((1, 512, f), np.float32), np.zeros((1, f), np.float32)]
        return [np.zeros(feed["f0"].shape[1] * kokoro_trt.HOP, np.float32)]


class _Worker:
    """plugins.ort_worker's worker: sessions by key, as KokoroORT loads them."""

    def __init__(self, providers):
        self.providers, self.loaded, self.unloaded = providers, {}, []

    def load(self, key, path, providers, options):
        session = _Session(path, options, list(self.providers))
        self.loaded[key] = session
        return session

    def unload(self, key):
        self.unloaded.append(key)


def _fake_ort(monkeypatch, providers=("CUDAExecutionProvider", "CPUExecutionProvider")):
    from plugins import ort_worker

    worker = _Worker(providers)
    monkeypatch.setattr(ort_worker, "get_worker", lambda: worker)
    return worker


def _ort_runtime(tmp_path, max_duration=512):
    return kokoro_trt.KokoroORT(tmp_path / "encoder.onnx", tmp_path / "acoustic.onnx",
                                vocoder=tmp_path / "vocoder-polyphase.onnx", max_duration=max_duration)


def test_onnx_runtime_backend_keeps_the_plans_contract(monkeypatch, tmp_path):
    _fake_ort(monkeypatch)
    runtime = _ort_runtime(tmp_path)
    tokens = np.array([[0, 5, 6, 0]], dtype=np.int64)
    audio, duration = runtime.infer(tokens, np.zeros((1, 256), np.float32), 1.0)
    assert duration.tolist() == [2, 2, 2, 2] and not runtime.host_excitation
    # what the adapter checks after every chunk: 2 x HOP samples per duration frame
    assert audio.size == 2 * kokoro_trt.HOP * int(duration.sum())
    encoder, acoustic, _ = runtime._sessions
    assert encoder.providers[0] == "CUDAExecutionProvider"
    fed = acoustic.feeds[0]["indices"]
    assert fed.dtype == np.int32 and fed.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert encoder.feeds[0]["speed"].shape == (1,)


def test_onnx_runtime_backend_reports_too_long_before_the_acoustic_stage(monkeypatch, tmp_path):
    _fake_ort(monkeypatch)
    runtime = _ort_runtime(tmp_path, max_duration=7)
    with pytest.raises(kokoro_trt.SequenceTooLong):
        runtime.infer(np.zeros((1, 4), np.int64), np.zeros((1, 256), np.float32), 1.0)
    assert runtime._sessions[1].feeds == []


def test_onnx_runtime_backend_refuses_to_run_without_cuda(monkeypatch, tmp_path):
    worker = _fake_ort(monkeypatch, providers=("CPUExecutionProvider",))
    with pytest.raises(RuntimeError, match="CUDA"):
        _ort_runtime(tmp_path)
    # nothing is left resident in the worker's child
    assert sorted(worker.unloaded) == sorted(worker.loaded)


def test_closing_the_onnx_backend_unloads_its_sessions_from_the_worker(monkeypatch, tmp_path):
    worker = _fake_ort(monkeypatch)
    _ort_runtime(tmp_path).close()
    assert len(worker.loaded) == 3 and sorted(worker.unloaded) == sorted(worker.loaded)


def test_a_release_without_plans_loads_its_onnx_stages(monkeypatch, tmp_path):
    import json
    import sys
    import types

    _fake_ort(monkeypatch)
    monkeypatch.setitem(sys.modules, "plugins.kokoro_trt_frontend",
                        types.SimpleNamespace(LANGUAGES=("zh", "en"), Frontend=lambda root, languages, lexicon=None: _Frontend()))
    np.save(tmp_path / "v.npy", np.zeros((1, 256), np.float32))
    (tmp_path / "vocab.json").write_text(json.dumps({"a": 1}))
    (tmp_path / "manifest.json").write_text(json.dumps({
        "sample_rate": 24000, "precision": "float32", "languages": ["zh", "en"],
        "voicepacks": {"v": "v.npy"}, "default_voicepack": "v", "max_duration_frames": 512,
        "onnx_files": {"encoder": "onnx/encoder.onnx", "acoustic": "onnx/acoustic.onnx",
                       "vocoder": "onnx/vocoder-polyphase.onnx"}}))
    adapter = kokoro_trt.KokoroTRTAdapter(tmp_path)
    assert isinstance(adapter._runtime, kokoro_trt.KokoroORT)
    assert adapter._runtime.max_duration == 512


# ── host-side harmonic source ─────────────────────────────────────────────────

def test_harmonic_excitation_matches_the_vocoder_inputs():
    f0 = np.linspace(0, 220, 40, dtype=np.float32)[None, :]
    phase, noise = kokoro_trt.harmonic_excitation(f0)
    assert phase.shape == noise.shape == (1, 40 * kokoro_trt.HOP, kokoro_trt.HARMONICS)
    assert phase.dtype == noise.dtype == np.float32
    assert np.all(np.diff(phase[0, :, 0]) >= -1e-3), "phase must accumulate"
    again = kokoro_trt.harmonic_excitation(f0)
    assert np.array_equal(phase, again[0]) and np.array_equal(noise, again[1])


# ── adapter text handling, around a fake runtime and frontend ──────────────────

class _Frontend:
    def __init__(self, evidence=None):
        self.evidence = evidence

    def language_evidence(self, text):
        return self.evidence

    def bilingual_sentence_groups(self, text, language):
        return []

    def iter_phonemes(self, text, language):
        yield "ab ab ab ab"


class _Runtime:
    def __init__(self, too_long_above=None):
        self.calls, self.tokens, self.too_long_above = [], [], too_long_above

    def infer(self, tokens, style, speed):
        self.calls.append(tokens.shape[1])
        self.tokens.append(tokens[0, 1:-1].tolist())
        if self.too_long_above and tokens.shape[1] > self.too_long_above:
            raise kokoro_trt.SequenceTooLong("too long")
        duration = np.ones(tokens.shape[1], dtype=np.int64)
        return np.full(2 * kokoro_trt.HOP * tokens.shape[1], 0.3, dtype=np.float32), duration


def _adapter(languages=("zh", "en"), evidence=None, runtime=None):
    adapter = object.__new__(kokoro_trt.KokoroTRTAdapter)
    adapter.LANGUAGES = languages
    adapter._vocab = {"a": 1, "b": 2, " ": 3}
    adapter._styles = {"01yuewen": np.zeros((1, 256), np.float32),
                       "02zhushou": np.ones((1, 256), np.float32)}
    adapter._slugs = {"01yuewen": "01yuewen", "02zhushou": "02zhushou", "知性从容-女声": "02zhushou"}
    adapter._lock = kokoro_trt.threading.Lock()
    adapter._state_lock = kokoro_trt.threading.Lock()
    adapter._last_language = None
    adapter._phoneme_s = None
    adapter._frontend = _Frontend(evidence)
    adapter._runtime = runtime or _Runtime()
    adapter.set_speed(1.0)
    adapter.set_language("auto")
    adapter.set_voicepack("01yuewen")
    return adapter


def test_voicepack_by_label_or_slug_and_unknown_is_refused():
    adapter = _adapter()
    adapter.set_voicepack("知性从容-女声")
    assert adapter._voicepack == "02zhushou"
    with pytest.raises(ValueError):
        adapter.set_voicepack("Bright & Friendly - Male")      # phanthyvoice-multi's, not this model's


def test_a_language_outside_the_model_is_refused_and_auto_falls_back():
    adapter = _adapter(evidence="de")
    with pytest.raises(ValueError):
        adapter.set_language("de")
    assert adapter._resolve_language("Guten Tag") == "en"
    assert adapter._resolve_language("你好 Tag") == "zh"


def test_text_without_language_evidence_keeps_the_last_language():
    adapter = _adapter(evidence="en")
    b"".join(adapter.synthesize_stream("hello"))
    adapter._frontend.evidence = None
    assert adapter._resolve_language("12345") == "en"


def test_a_too_long_chunk_is_split_rather_than_truncated():
    runtime = _Runtime(too_long_above=8)
    pcm = b"".join(_adapter(runtime=runtime).synthesize_stream("x"))
    assert runtime.calls[0] == 13 and all(n <= 8 for n in runtime.calls[1:])
    spoken = [t for call in runtime.tokens[1:] for t in call if t != 3]   # 3 = space
    assert spoken == [1, 2] * 4, "phonemes lost or repeated"
    assert len(pcm) > 0


def test_symbols_outside_the_vocabulary_are_dropped_and_the_rest_is_read():
    """LLM text is markdown: `**`, `#`, `- `. Raising silenced the utterance."""
    runtime = _Runtime()
    adapter = _adapter(runtime=runtime)
    adapter._frontend.iter_phonemes = lambda text, language: iter(["## ab *ab* - ab\\"])
    pcm = b"".join(adapter.synthesize_stream("x"))
    assert pcm and runtime.tokens == [[1, 2, 3, 1, 2, 3, 1, 2]]


def test_nothing_speakable_is_silent_not_an_error():
    runtime = _Runtime()
    adapter = _adapter(runtime=runtime)
    adapter._frontend.iter_phonemes = lambda text, language: iter(["** -- ##"])
    assert b"".join(adapter.synthesize_stream("x")) == b"" and runtime.calls == []


def test_card_labels_resolve_to_the_release_voicepack_ids():
    """The card's labels are ours: each must name a voicepack the release ships."""
    shipped = {"phanthyvoice-multi": {"01_mingliang", "02_wenrun", "03_yangguang",
                                      "04_wennuan", "05_ruizhi", "06_chenwen"},
               "phanthyvoice-zh-en": {"01yuewen", "02zhushou", "03yuanqi",
                                      "04nuantang", "05zhilan", "06qingyan"}}
    for engine, spec in tts.KOKORO_TRT_ENGINES.items():
        assert set(spec["voicepacks"].values()) == shipped[engine]


def test_chunk_joins_keep_a_natural_pause_not_the_padding():
    """Each inference pads both ends; joined raw, chunks stalled ~1 s apart."""
    rate = kokoro_trt.SAMPLE_RATE
    speech = np.full(rate, 0.3, np.float32)
    padded = np.concatenate([np.zeros(rate // 2, np.float32), speech, np.zeros(rate // 2, np.float32)])
    sentence = kokoro_trt.trim_silence(padded, "ni↓xau↓.")
    clause = kokoro_trt.trim_silence(padded, "ni↓xau↓,")
    word = kokoro_trt.trim_silence(padded, "ni↓xau↓")
    assert sentence.size == rate + int(0.02 * rate) + int(0.25 * rate)
    assert clause.size == rate + int(0.02 * rate) + int(0.12 * rate)
    assert word.size == rate + int(0.02 * rate) + int(0.03 * rate)
    assert kokoro_trt.trim_silence(np.zeros(rate, np.float32), ".").size == 0


def test_a_chunk_is_cut_to_what_the_remaining_audio_can_cover(monkeypatch):
    """After a short first clause, a long sentence must not arrive after playback ran dry."""
    adapter = _adapter(runtime=_Runtime())
    long = " ".join(["ab"] * 40) + "."
    adapter._frontend.iter_phonemes = lambda text, language: iter(["ab.", long])
    clock = iter(range(0, 10_000))
    monkeypatch.setattr(kokoro_trt, "monotonic", lambda: next(clock) * 0.01)
    adapter._phoneme_s = 0.02          # slow: 40 words cannot fit after a 3-phoneme clause
    b"".join(adapter.synthesize_stream("x"))
    sizes = adapter._runtime.calls[1:]
    assert len(sizes) > 1 and max(sizes) - 2 < len(long), "the long sentence went in whole"
    spoken = [t for call in adapter._runtime.tokens[1:] for t in call if t not in (3, 4)]
    assert spoken == [1, 2] * 40, "phonemes lost or repeated"


@pytest.mark.parametrize("given, spoken", [
    ("重要性。\\n\\n## 行为要求\\n- 直接阅读", "重要性。\n\n## 行为要求\n- 直接阅读"),
    ("第一行\\r\\n第二行\\t第三列", "第一行\n第二行 第三列"),
    ("A &amp; B&nbsp;C &lt;tag&gt; &#20320;&#x597D;", "A & B C <tag> 你好"),
    # Left alone: an escaped backslash, a bare ampersand, a path, code.
    ("写成 \\\\n 表示换行", "写成 \\\\n 表示换行"),
    ("R&D 和 AT&T", "R&D 和 AT&T"),
    ("打开 C:\\new\\test.txt 看看", "打开 C:\\new\\test.txt 看看"),
    ("运行 `print(\"a\\nb\")` 即可", "运行 `print(\"a\\nb\")` 即可"),
])
def test_literal_escapes_are_not_read_aloud(given, spoken):
    from plugins.kokoro_trt_frontend import protected_spans

    assert kokoro_trt.unescape_text(given, protected_spans(given)) == spoken


@pytest.mark.parametrize("tail, pause", [("ni↓xau↓。", 0.25), ("ni↓xau↓，", 0.12),
                                         ("ni↓xau↓…", 0.25), ("ni↓xau↓.」", 0.25)])
def test_cjk_punctuation_and_closing_quotes_keep_their_pause(tail, pause):
    rate = kokoro_trt.SAMPLE_RATE
    padded = np.concatenate([np.zeros(rate // 2, np.float32),
                             np.full(rate, 0.3, np.float32), np.zeros(rate // 2, np.float32)])
    assert kokoro_trt.trim_silence(padded, tail).size == rate + int(0.02 * rate) + int(pause * rate)


def test_chunk_edges_fade_so_joins_do_not_click():
    rate = kokoro_trt.SAMPLE_RATE
    out = kokoro_trt.trim_silence(np.concatenate([np.zeros(rate // 2, np.float32),
                                                  np.full(rate, 0.3, np.float32),
                                                  np.zeros(rate // 2, np.float32)]), "a.")
    assert abs(float(out[0])) < 1e-2 and abs(float(out[-1])) < 1e-2


def test_a_bilingual_utterance_starting_in_english_is_grouped_too():
    adapter = _adapter(evidence="en")
    calls = []
    adapter._frontend.bilingual_sentence_groups = lambda text, language: calls.append(language) or []
    b"".join(adapter.synthesize_stream("Hello. 我们用的是 Jetson。"))
    assert calls == ["en"]


def test_an_unspaced_too_long_chunk_still_makes_progress():
    """phoneme_chunks() raises on phonemes with no word boundary; splitting in half must not."""
    runtime = _Runtime(too_long_above=6)
    adapter = _adapter(runtime=runtime)
    adapter._frontend.iter_phonemes = lambda text, language: iter(["a" * 20])
    pcm = b"".join(adapter.synthesize_stream("x"))
    played = [t for call in runtime.tokens if len(call) + 2 <= 6 for t in call]
    assert pcm and played == [1] * 20, "phonemes lost, repeated or never split small enough"


def test_warmup_leaves_the_configured_language_alone():
    adapter = _adapter()
    adapter.set_language("en")
    adapter.warmup()
    assert adapter._language == "en" and adapter._last_language is None


def test_a_quantity_counted_in_wan_or_yi_keeps_its_unit(monkeypatch):
    """"100亿 kWh": the number rules used to take "100亿" and leave kWh spelled K-W-H."""
    from plugins import kokoro_trt_frontend as fe

    cfg = {"units": {"kWh": {"zh": ["千瓦时"]}, "%": {"zh": ["百分之"]}, "m": {"zh": ["米"]}},
           "unit_symbol_aliases": {"千瓦时": "kWh"}, "quantity_templates": {"%": {"zh": "百分之{number}"}},
           "contextual_units": {"m": {}}}
    monkeypatch.setattr(fe, "_config", lambda: cfg)
    fe._zh_magnitude_unit_pattern.cache_clear()
    try:
        pattern = fe._zh_magnitude_unit_pattern()
        match = pattern.search("运送了100亿 kWh电力到灾区")
        assert (match["n"], match["mag"], match["u"]) == ("100", "亿", "kWh")
        assert pattern.search("1.5万kWh")["mag"] == "万"
        assert pattern.search("100亿 m") is None, "a contextual unit is left to its own rules"
        assert pattern.search("100亿 kWh/年") is None, "a compound unit is left alone"
    finally:
        fe._zh_magnitude_unit_pattern.cache_clear()


@pytest.mark.parametrize("word, phones, expected", [
    ("一千亿", ["yi1", "qian1", "yi4"], ["yi4", "qian1", "yi4"]),
    ("一百", ["yi1", "bai3"], ["yi4", "bai3"]),
    ("一万", ["yi1", "wan4"], ["yi2", "wan4"]),
    ("十一万", ["shi2", "yi1", "wan4"], ["shi2", "yi1", "wan4"]),
    ("一二三", ["yi1", "er4", "san1"], ["yi1", "er4", "san1"]),
    ("一点五万", ["yi4", "dian3", "wu3", "wan4"], ["yi1", "dian3", "wu3", "wan4"]),
    ("一点儿", ["yi4", "dian3", "er5"], ["yi4", "dian3", "er5"]),
])
def test_a_leading_yi_in_a_number_changes_tone(word, phones, expected):
    from plugins.kokoro_trt_frontend import _numeral_yi

    assert _numeral_yi(word, phones) == expected


def test_dropped_symbols_are_logged_bounded_and_escaped(caplog):
    """The text comes from the request; one warning must not carry all of it."""
    adapter = _adapter()
    junk = "".join(chr(0x4E00 + i) for i in range(500))
    adapter._frontend.iter_phonemes = lambda text, language: iter(["ab " + junk + " ab"])
    with caplog.at_level("WARNING", logger=kokoro_trt.log.name):
        b"".join(adapter.synthesize_stream("x"))
    (record,) = [r for r in caplog.records if "outside the vocabulary" in r.getMessage()]
    message = record.getMessage()
    assert "dropping 500 symbol(s)" in message and len(message) < 200 and message.isascii()


def test_dictionary_pattern_matches_like_a_plain_alternation():
    """The first-letter grouping is a speed-up only: same matches, same winner."""
    import re
    from plugins.kokoro_trt_frontend import _LATIN_LETTERS, dictionary_pattern

    forms = [("ModelHub", False), ("Model", True), ("model", True), ("GPU", True),
             ("gpus", False), ("Rise VGPU", True), ("∞", True), ("ΔE", True), (" kW", True)]
    alternatives = []
    for index, (form, case_sensitive) in enumerate(forms):
        body = re.escape(form).replace(r"\ ", r"[ \t]+")
        body = body if case_sensitive else "(?i:" + body + ")"
        alternatives.append((len(form), f"(?P<w{index}>{body})", form[0], case_sensitive))
    word = _LATIN_LETTERS + r"0-9_̀-ͯ"
    plain = re.compile(rf"(?<![{word}])(?:"
                       + "|".join(b for _, b in sorted((a[:2] for a in alternatives), reverse=True))
                       + rf")(?![{word}]|\.[{word}])")
    grouped = dictionary_pattern(alternatives)
    for text in ("我们的MODELHUB和Model、model跑在GPU上，GPUS也行", "Rise  VGPU是∞，ΔE=1",
                 "功率5\tkW", "Modelhub.x ModelHubs GPU.io", "纯中文没有任何术语。", ""):
        assert ([(m.span(), m.lastgroup) for m in grouped.finditer(text)]
                == [(m.span(), m.lastgroup) for m in plain.finditer(text)]), text
    assert grouped.search("MODELHUB").lastgroup == "w0"     # case-insensitive, longest first
    assert grouped.search("Model").lastgroup == "w1"


def test_phoneme_chunks_splits_long_unpunctuated_cantonese_at_tone_boundaries():
    """Unspaced Cantonese clauses >220 IPA symbols must split cleanly at tone boundaries."""
    from plugins.kokoro_trt_frontend import phoneme_chunks

    long_yue = ("kɐm¹jɐt̚⁶ŋɔː⁵tei⁶hɐi²kwɔːŋ²ʦɐu¹ʦiːn²tʰɛːŋ¹" * 8)
    chunks = phoneme_chunks(long_yue, limit=220)
    assert len(chunks) >= 2
    assert all(len(c) <= 220 for c in chunks)
    assert "".join(chunks) == long_yue


def test_cantonese_han_routing_guards_mandarin_false_positives():
    """Word-boundary statistical router keeps Mandarin compounds zh while routing Cantonese yue."""
    from plugins.kokoro_trt_frontend import _detect_han_language

    for zh_text in (
        "平时上网呢只需要一台路由器就够了。",
        "回归模型的决定系数达到零点九八。",
        "外部设备连接成功，请检查电源。",
        "全部设备已上线运行。",
        "内部机制需要进一步优化。",
        "头部机构与头部机器人厂商达成合作。",
        "总部机房温度保持在二十二度。",
        "从学校到机场大约需要四十分钟。",
        "把参数调校到最佳状态。",
        "这是一家主打美食早餐的连锁店。",
        "好似春风吹过江南大地。",
        "请问香港的粤语唔该在普通话里是什么意思？",
        "重点解决节点解析与焦点问题。",
        "浮点算力达到一百，矩阵间延迟低于两毫秒。",
        "你帮我点算一下库存数量。",
        "这篇评论角度非常犀利。",
        "这件衣服好贵呀！",
        "问君能有几多愁，恰似一江春水向东流。",
        "明月几时有，把酒问青天。",
    ):
        assert _detect_han_language(zh_text) == "zh", zh_text

    for yue_text in (
        "唔该晒！",
        "几多钱呀？",
        "今日天气几好，听日去饮茶。",
        "请问你系想上午定系下午嚟？梗系上午好啲啦！",
        "部机喺 Jetson Orin 跑 4K@60fps 好顺。",
        "可唔可以帮我 check 吓呢个 bug？",
        "今日我哋喺广州展厅睇吓最新嘅具身机器人。",
        "真系唔知点算好，你帮我睇吓啦。",
    ):
        assert _detect_han_language(yue_text) == "yue", yue_text


def test_explicit_language_alias_in_config_and_speak(_female):
    """Explicit language alias routes cleanly without leaking kokoro-multi's tts_language."""
    plugin, holder = _female
    res = plugin.dispatch("tts", {"action": "config", "language": "yue", "tts_language": "en-us"})
    assert res["rebuilt"] is False
    assert holder["adapter"].languages == ["yue"]


def test_first_chunk_split_only_at_natural_punctuation_stops():
    """Opening chunk splits ONLY at genuine clause punctuation (never mid-clause) on segment 0."""
    # Case 1: punctuation stop inside [18, 120] -> splits right at comma
    with_comma = " ".join(["ab"] * 8) + ", " + " ".join(["ab"] * 30) + "."
    parts_c = kokoro_trt._split_first_chunk(with_comma)
    assert len(parts_c) == 2 and parts_c[0].endswith(",") and len(parts_c[0]) <= 120
    assert "".join(parts_c[0].split()) + "".join(parts_c[1].split()) == "".join(with_comma.split())

    # Case 2: unpunctuated clause -> NEVER chops mid-clause (preserves natural prosody)
    runtime = _Runtime()
    adapter = _adapter(runtime=runtime)
    adapter._vocab[","] = 4
    adapter._vocab["."] = 5
    long_no_comma = " ".join(["ab"] * 40) + "."
    adapter._frontend.iter_phonemes = lambda text, language: iter([long_no_comma])
    b"".join(adapter.synthesize_stream("x", first_segment=True))
    assert len(runtime.calls) == 1, "unpunctuated clause must stay intact for natural prosody"

    # Case 3: comma-separated opening sentence splits on segment 0, NOT on segment 1+
    runtime2 = _Runtime()
    adapter2 = _adapter(runtime=runtime2)
    adapter2._vocab[","] = 4
    adapter2._vocab["."] = 5
    adapter2._frontend.iter_phonemes = lambda text, language: iter([with_comma])
    b"".join(adapter2.synthesize_stream("x", first_segment=True))
    assert len(runtime2.calls) == 2 and runtime2.calls[0] - 2 == len(parts_c[0])
    spoken = [t for call in runtime2.tokens for t in call if t != 3]
    assert spoken == [1, 2] * 8 + [4] + [1, 2] * 30 + [5], "phonemes lost or repeated"

    runtime3 = _Runtime()
    adapter3 = _adapter(runtime=runtime3)
    adapter3._vocab[","] = 4
    adapter3._vocab["."] = 5
    adapter3._frontend.iter_phonemes = lambda text, language: iter([with_comma])
    b"".join(adapter3.synthesize_stream("x", first_segment=False))
    assert len(runtime3.calls) == 1


def test_resolve_language_fast_path_reuses_han_hint():
    """Passing han_language_hint skips duplicate language_evidence scans on Han segments."""
    calls = []
    adapter = _adapter(languages=("zh", "en", "yue"))
    adapter._frontend.language_evidence = lambda text: calls.append(text) or "zh"
    assert adapter._resolve_language("欢迎来到第四范式。", han_language_hint="zh") == "zh"
    assert adapter._resolve_language("今日天气几好。", han_language_hint="yue") == "yue"
    assert calls == []


def test_benchmark_mode_disables_budget_chopping_on_long_passages():
    """In benchmark mode, slow per-phoneme EMA must never chop mid-article sentences to 24 ph."""
    adapter = _adapter(runtime=_Runtime())
    adapter._vocab["."] = 4
    adapter._benchmark = True
    long_sent = " ".join(["ab"] * 40) + "."
    adapter._frontend.iter_phonemes = lambda text, language: iter(["ab.", long_sent])
    adapter._phoneme_s = 0.05  # slow under 3-container contention
    b"".join(adapter.synthesize_stream("x", first_segment=False))
    assert adapter._runtime.calls == [5, len(long_sent) + 2], "benchmark mode must keep intact sentences"


def test_english_named_date_percent_range_and_parenthesized_inequality(monkeypatch):
    """Trailing-period abbreviated dates, % ranges, and (p < 0.01) normalize cleanly in en."""
    pytest.importorskip("num2words")
    from plugins import kokoro_trt_frontend as fe

    cfg = {
        "months": {"en": ["January", "February", "March", "April", "May", "June",
                          "July", "August", "September", "October", "November", "December"]},
        "digits": {"en": ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]},
        "operator_words": {"en": {"less": "less than", "greater": "greater than", "le": "less than or equal to",
                                  "ge": "greater than or equal to", "equals": "equals", "ne": "not equal to",
                                  "approx": "approximately equal to", "plus": "plus", "minus": "minus",
                                  "times": "times", "divide": "divided by", "pm": "plus or minus",
                                  "negative": "negative", "positive": "positive", "dot": "dot",
                                  "dash": "hyphen", "slash": "slash", "point": "point",
                                  "left": "left parenthesis", "right": "right parenthesis"}},
        "units": {"%": {"en": ["percent"]}},
        "unit_symbol_aliases": {},
        "quantity_templates": {},
        "contextual_units": {},
        "identifier_prefixes": {"en": []},
        "numeric_identifier_prefixes": {"en": []},
        "native_abbreviations": {},
        "technical_code_prefixes": {},
        "integer_count_nouns": {},
        "duration_cues": {"en": []},
        "ambiguous_clock_cues": {"en": []},
        "math_cues": {"en": []},
        "constant_words": {"en": {}},
        "math_function_words": {"en": {}},
        "letters": {"en": {}},
        "literal_symbol_words": {},
        "version_prefix_words": {},
    }
    monkeypatch.setattr(fe, "_config", lambda: cfg)
    fe._unit_pattern.cache_clear()
    try:
        spk_d, _ = fe.normalize_notation("Milestones on Jan 1 and Dec 25.", "en")
        assert "January first" in spk_d and "December twenty-fifth." in spk_d
        spk_p, _ = fe.normalize_notation("Latency dropped by 15.5%–22.3% (p < 0.01).", "en")
        assert "fifteen point five percent to twenty-two point three percent" in spk_p
        assert "less than" in spk_p
        spk_n, _ = fe.normalize_notation("Ranked #1, call +1 (800) 555-0199.", "en")
        assert "number one" in spk_n and "plus one, eight zero zero, five five five, zero one nine nine" in spk_n
    finally:
        fe._unit_pattern.cache_clear()


def test_yue_liang_preserves_decimals_and_squared_power():
    """Cantonese 二->两 must never corrupt decimal '.2' or '二次方', while keeping '2个/2000蚊/2公里'."""
    from plugins import kokoro_trt_frontend as fe

    assert fe._apply_yue_liang("密度一点二千克每立方米") == "密度一点二千克每立方米"
    assert fe._apply_yue_liang("增长二点二倍，延迟零点二秒，距离一点二公里") == "增长二点二倍，延迟零点二秒，距离一点二公里"
    assert fe._apply_yue_liang("加速度九点八米每二次方秒") == "加速度九点八米每二次方秒"
    assert fe._apply_yue_liang("二个箱，二只猫，二千蚊，二万蚊，二公里") == "两个箱，两只猫，两千蚊，两万蚊，两公里"


def test_benchmark_natural_clause_split_cuts_long_punctuated_sentences_without_mid_clause_chopping():
    """Benchmark mode splits long multi-clause sentences ONLY at punctuation stops, keeping unpunctuated clauses intact."""
    from plugins import kokoro_trt

    clause = " ".join(["ab"] * 15)  # 44 chars
    punct_long = f"{clause}, {clause}, {clause}, {clause}."
    parts = kokoro_trt._split_natural_clauses(punct_long)
    assert len(parts) >= 2
    assert all(len(p) <= kokoro_trt.BENCHMARK_MAX_PHONEMES for p in parts)
    assert all(p.endswith((",", ".")) for p in parts)
    assert "".join(p.replace(" ", "") for p in parts) == punct_long.replace(" ", "")

    # Unpunctuated 160-char clause stays intact (zero mid-clause chopping)
    no_punct = " ".join(["ab"] * 53) + "."
    assert kokoro_trt._split_natural_clauses(no_punct) == [no_punct]


def test_zh_yue_repeated_unit_range_and_trig_brackets(monkeypatch):
    """Repeated-unit ranges (100元-200元) read '到' (never '负') and simple sin(π/2) omits spoken brackets."""
    pytest.importorskip("cn2an")
    from plugins import kokoro_trt_frontend as fe

    cfg = {
        "digits": {"zh": ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]},
        "operator_words": {"zh": {
            "less": "小于", "greater": "大于", "le": "小于等于", "ge": "大于等于",
            "equals": "等于", "ne": "不等于", "approx": "约等于",
            "plus": "加", "minus": "减", "times": "乘", "divide": "除以", "pm": "正负",
            "negative": "负", "positive": "正", "dot": "点", "dash": "杠", "slash": "斜杠",
            "point": "点", "left": "左括号", "right": "右括号",
            "square": "的平方", "cube": "的立方", "power": "的{n}次方", "sqrt": "根号",
        }},
        "units": {
            "r/min": {"zh": ["转每分钟"]},
            "kg/m³": {"zh": ["千克每立方米"]},
            "m/s²": {"zh": ["米每二次方秒"]},
        },
        "unit_symbol_aliases": {},
        "quantity_templates": {},
        "contextual_units": {},
        "identifier_prefixes": {"zh": []},
        "numeric_identifier_prefixes": {"zh": []},
        "native_abbreviations": {},
        "technical_code_prefixes": {},
        "integer_count_nouns": {},
        "duration_cues": {"zh": []},
        "ambiguous_clock_cues": {"zh": []},
        "math_cues": {"zh": []},
        "constant_words": {"zh": {"π": "派"}},
        "math_function_words": {"zh": {"sin": "正弦"}},
        "letters": {"zh": {}},
        "literal_symbol_words": {},
        "version_prefix_words": {},
    }
    monkeypatch.setattr(fe, "_config", lambda: cfg)
    fe._unit_pattern.cache_clear()
    try:
        spk_r, _ = fe.normalize_notation("预算100元-200元，距离50米-100米，转速3000r/min。", "zh")
        assert "一百元到二百元" in spk_r and "负" not in spk_r
        assert "五十米到一百米" in spk_r
        assert "三千转每分钟" in spk_r
        spk_m, _ = fe.normalize_notation("sin(π/2)=1", "zh")
        assert "左括号" not in spk_m and "右括号" not in spk_m
        spk_y, _ = fe.normalize_notation("2026-12-28嗰日，100蚊-200蚊，密度1.2kg/m³，加速度9.8m/s²。", "yue")
        assert "二十八号嗰日" in spk_y and "日嗰日" not in spk_y
        assert "一百蚊到两百蚊" in spk_y or "一百蚊到二百蚊" in spk_y
        assert "负" not in spk_y
        assert "一点二千克" in spk_y and "一点两" not in spk_y
        assert "二次方秒" in spk_y and "两次方" not in spk_y
    finally:
        fe._unit_pattern.cache_clear()


def test_zh_v4_ranges_slash_specs_ipv4_log10_and_greek_math(monkeypatch):
    """Ordinal/clock/SI/bare ranges never read '负'; slash specs, bare IPv4, log10, Δx/Δt, and integral fractions normalize."""
    pytest.importorskip("cn2an")
    from plugins import kokoro_trt_frontend as fe

    cfg = {
        "digits": {"zh": ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]},
        "operator_words": {"zh": {
            "less": "小于", "greater": "大于", "le": "小于等于", "ge": "大于等于",
            "equals": "等于", "ne": "不等于", "approx": "约等于",
            "plus": "加", "minus": "减", "times": "乘以", "divide": "除以", "pm": "正负",
            "negative": "负", "positive": "正", "dot": "点", "dash": "杠", "slash": "斜杠",
            "point": "点", "left": "左括号", "right": "右括号",
            "square": "的平方", "cube": "的立方", "power": "的{n}次方", "sqrt": "根号",
        }},
        "units": {
            "m": {"zh": ["米"]},
            "V": {"zh": ["伏"]}, "Hz": {"zh": ["赫兹"]}, "GHz": {"zh": ["吉赫兹"]},
            "A": {"zh": ["安"]}, "°C": {"zh": ["摄氏度"]}, "°F": {"zh": ["华氏度"]},
        },
        "unit_symbol_aliases": {"℃": "°C", "℉": "°F"},
        "quantity_templates": {},
        "contextual_units": {"A": {"zh": ["电流"]}},
        "identifier_prefixes": {"zh": []},
        "numeric_identifier_prefixes": {"zh": []},
        "native_abbreviations": {},
        "technical_code_prefixes": {},
        "integer_count_nouns": {},
        "duration_cues": {"zh": []},
        "ambiguous_clock_cues": {"zh": []},
        "math_cues": {"zh": []},
        "constant_words": {"zh": {"π": "派"}},
        "math_function_words": {"zh": {"log": "对数"}},
        "letters": {"zh": {"x": "X", "t": "T"}},
        "literal_symbol_words": {},
        "version_prefix_words": {},
    }
    monkeypatch.setattr(fe, "_config", lambda: cfg)
    fe._unit_pattern.cache_clear()
    try:
        spk1, _ = fe.normalize_notation("第1-3季度上午8-12点，高度0.5-1.5m，pH值6.8-7.2。", "zh")
        assert "第一到三季度" in spk1 and "八到十二点" in spk1
        assert "零点五到一点五米" in spk1 and "六点八到七点二" in spk1
        assert "负" not in spk1
        spk2, _ = fe.normalize_notation("220V/50Hz，2.4GHz/5GHz，100°C/212°F，12V 3A，5V/2A。", "zh")
        assert "二百二十伏" in spk2 and "五十赫兹" in spk2
        assert "二点四吉赫兹" in spk2 and "五吉赫兹" in spk2
        assert "一百摄氏度" in spk2 and "二百一十二华氏度" in spk2
        assert "十二伏 三安" in spk2 and "五伏/二安" in spk2
        spk3, _ = fe.normalize_notation("192.168.1.1", "zh")
        assert spk3.replace(" ", "") == "一九二点一六八点一点一"
        spk4, _ = fe.normalize_notation("log10(100)=2，∫₀¹x²dx=1/3，Δx/Δt", "zh")
        assert "以十为底" in spk4 and "等于二" in spk4
        assert "等于三分之一" in spk4
        assert "德尔塔" in spk4 and "除以" in spk4
        spk5, _ = fe.normalize_notation(
            "下午3-5pm开会，2-4pm来访，10-11am面试，支持GPT-4、GPT-4o、UTF-8、Top-1、C++17、1920x1080和15x-20x，"
            "220V/50Hz供电，5V/2A快充，湿度40%~60%RH，胜率4/5，地图1:10000，手机13812345678，香港+852 9123 4567，"
            "HK$100-HK$200，x→0，||v||₂=5，x||y||z，2H₂+O₂=2H₂O。",
            "zh",
        )
        assert "皮米" not in spk5 and "减" not in spk5 and "亿" not in spk5 and "RH" not in spk5
        assert "下午三点到五点" in spk5 and "下午两点到四点" in spk5 and "上午十点到十一点" in spk5
        assert "GPT 四" in spk5 and "GPT 四 O" in spk5 and "UTF 八" in spk5 and "Top 一" in spk5
        assert "C 加加 十七" in spk5 and "一千九百二十乘一千零八十" in spk5 and "十五倍到二十倍" in spk5
        assert "二百二十伏/五十赫兹供电" in spk5 and "五伏/二安快充" in spk5
        assert "百分之四十到百分之六十" in spk5 and "五分之四" in spk5 and "地图一比一万" in spk5
        assert "一三八、一二三四、五六七八" in spk5 and "加八五二、九一二三、四五六七" in spk5
        assert "一百到二百港元" in spk5 and "X趋近于零" in spk5 and "V的二范数" in spk5 and "x||y||z" in spk5
        # Mandarin & Cantonese 二/两 normalization (convert safe measures/magnitudes/clocks; protect idioms/ordinals)
        import cn2an as _cn2an
        zh_l = fe._apply_han_liang(_cn2an.transform(fe.normalize_notation("2个苹果，2000元，20000人，2小时，下午2点，2-3天", "zh")[0], "an2cn"), "zh")
        assert zh_l == "两个苹果，两千元，两万人，两小时，下午两点，两到三天"
        zh_keep = fe._apply_han_liang(_cn2an.transform(fe.normalize_notation("二次开发，二本大学，二年级，二分查找，第2个，12个，2.5米", "zh")[0], "an2cn"), "zh")
        assert zh_keep == "二次开发，二本大学，二年级，二分查找，第二个，十二个，二点五米"
        yue_keep = fe._apply_han_liang(_cn2an.transform(fe.normalize_notation("二次开发，二本大学，二年级，下午2点", "yue")[0], "an2cn"), "yue")
        assert yue_keep == "二次开发，二本大学，二年级，下午两点"
        # Chinese text adjacent to .SH tickers / filenames / emails must not get swallowed into _ADDRESS
        spk6, _ = fe.normalize_notation("股票6682.HK和06682.HK及600519.SH，打开config.yaml文件，联系hr@4paradigm.com的邮箱。", "zh")
        assert "六六八二 点 H K" in spk6 and "零六六八二 点 H K" in spk6 and "六零零五一九 点 S H" in spk6
        assert fe.protected_spans("打开config.yaml文件") == [(2, 13)]
        assert fe.protected_spans("联系hr@4paradigm.com的邮箱") == [(2, 18)]
    finally:
        fe._unit_pattern.cache_clear()
