"""Test biến thể tiền xử lý truy vấn tiếng Việt cho RQ3 (evaluation.vi_preprocess) và việc nối vào
benchmark (evaluation.corpus_v2_benchmark --query-variant)."""
import json
import sys
import unicodedata
from pathlib import Path

import pytest

import evaluation.corpus_v2_benchmark as benchmark
from evaluation import vi_preprocess as vp
from evaluation.translate_queries import collect_queries

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / vp.VARIANTS_FILE


def _queries():
    return {"q1": {"vi": "Người phụ nữ mặc áo đỏ", "split": "dev"},
            "q2": {"vi": "Đĩa trái cây đặt cạnh hộp ngũ cốc", "split": "dev"}}


def _fake_segment(text):
    return text.replace("phụ nữ", "phụ_nữ").replace("ngũ cốc", "ngũ_cốc")


def _build(queries=None):
    return vp.build_variants_file(queries or _queries(), segment=_fake_segment,
                                  segmenter={"name": "fake", "version": "0"})


# ---------------------------------------------------------------- phép biến đổi
def test_strip_diacritics_handles_d_bar_tone_marks_and_is_idempotent():
    assert vp.strip_diacritics("Đĩa đỏ, hộp ngũ cốc") == "Dia do, hop ngu coc"
    assert vp.strip_diacritics("Người phụ nữ") == "Nguoi phu nu"
    assert vp.strip_diacritics("plain ASCII 123") == "plain ASCII 123"
    once = vp.strip_diacritics("Chiếc cốc màu nâu nằm cạnh hộp")
    assert vp.strip_diacritics(once) == once


def test_nfd_changes_the_bytes_but_nfc_restores_the_original_exactly():
    text = "Người phụ nữ áo đỏ đưa cốc lên miệng uống"
    assert vp.to_nfd(text) != text and len(vp.to_nfd(text)) > len(text)
    assert vp.to_nfc(vp.to_nfd(text)) == text
    assert unicodedata.is_normalized("NFC", text)


def test_stripping_diacritics_loses_information():
    """Lý do bỏ dấu là phép đo khó: nhiều từ khác nghĩa trở nên giống hệt nhau."""
    assert vp.strip_diacritics("áo đỏ") == vp.strip_diacritics("áo đo") == "ao do"
    assert vp.strip_diacritics("cầm") == vp.strip_diacritics("cam") == "cam"


# ------------------------------------------------------------------- dựng file
def test_build_fills_every_variant_and_checks_nfc_roundtrip():
    data = _build()
    entry = data["queries"]["q1"]
    assert entry["nfd"] == vp.to_nfd(entry["vi"]) and entry["nodiac"] == "Nguoi phu nu mac ao do"
    assert entry["seg"] == "Người phụ_nữ mặc áo đỏ"
    assert data["nfc_restores_original"] is True and data["n_queries"] == 2
    assert set(data["variants"]) == {"nfd", "nodiac", "seg"}


def test_build_rejects_a_segmenter_that_changes_words_or_non_nfc_input():
    with pytest.raises(ValueError, match="tách từ làm đổi chữ"):
        vp.build_variants_file(_queries(), segment=str.lower, segmenter={})
    decomposed = {"q1": {"vi": vp.to_nfd("Người"), "split": "dev"}}
    with pytest.raises(ValueError, match="NFC"):
        vp.build_variants_file(decomposed, segment=lambda t: t, segmenter={})


# --------------------------------------------------------------------- nạp file
def _write(tmp_path, data):
    path = tmp_path / "variants.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_variant_returns_texts_and_provenance(tmp_path):
    path = _write(tmp_path, _build())
    texts, info = vp.load_variant(path, _queries(), "nodiac")
    assert texts["q2"] == "Dia trai cay dat canh hop ngu coc"
    assert info["variant"] == "nodiac" and info["source"] == "vi" and info["n_queries"] == 2
    assert info["n_changed_vs_original"] == 2 and len(info["variants_sha256"]) == 64
    assert info["segmenter"] is None
    _, seg_info = vp.load_variant(path, _queries(), "seg")
    assert seg_info["segmenter"]["name"] == "fake"


def test_load_variant_rejects_stale_missing_tampered_and_unknown(tmp_path):
    data = _build()
    path = _write(tmp_path, data)
    changed = {**_queries(), "q1": {"vi": "Câu khác hẳn", "split": "dev"}}
    with pytest.raises(vp.StaleVariantError, match="đã đổi"):
        vp.load_variant(path, changed, "nfd")
    extra = {**_queries(), "q3": {"vi": "Mới", "split": "dev"}}
    with pytest.raises(vp.StaleVariantError, match="chưa có"):
        vp.load_variant(path, extra, "nfd")
    data["queries"]["q1"]["nodiac"] = "Nguoi phu nu mac ao xanh"          # sửa tay
    with pytest.raises(vp.StaleVariantError, match="không khớp phép biến đổi"):
        vp.load_variant(_write(tmp_path, data), _queries(), "nodiac")
    data = _build()
    data["queries"]["q2"]["seg"] = "ĐĨA trái cây"                          # tách từ làm đổi chữ
    with pytest.raises(vp.StaleVariantError, match="seg"):
        vp.load_variant(_write(tmp_path, data), _queries(), "seg")
    with pytest.raises(ValueError, match="không hợp lệ"):
        vp.load_variant(path, _queries(), "lowercase")


def test_build_cli_explains_missing_underthesea(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "underthesea", None)      # import sẽ báo ImportError
    code = vp.main(["build", "--labels", str(ROOT / vp.LABELS), "--absent", str(ROOT / vp.ABSENT),
                    "--out", str(ROOT / "artifacts" / "should-not-exist.json")])
    assert code == 2 and "pip install underthesea" in capsys.readouterr().err
    assert not (ROOT / "artifacts" / "should-not-exist.json").exists()


# ----------------------------------------------------------------- dữ liệu thật
def _real_queries():
    labels = json.loads((ROOT / vp.LABELS).read_text(encoding="utf-8"))
    absent = json.loads((ROOT / vp.ABSENT).read_text(encoding="utf-8"))
    return collect_queries(labels, absent)


def test_real_variants_file_matches_current_labels_for_every_variant():
    """Bắt lỗi nhãn đổi mà quên chạy lại `build` ngay ở máy local, trước khi tốn lượt Kaggle."""
    queries = _real_queries()
    assert len(queries) == 80
    for variant in vp.VARIANTS:
        texts, info = vp.load_variant(FILE, queries, variant)
        assert set(texts) == set(queries) and info["n_queries"] == 80
    data = json.loads(FILE.read_text(encoding="utf-8"))
    assert set(data["queries"]) == set(queries)          # không chứa câu của nhãn đã bị loại
    assert data["segmenter"]["name"] == "underthesea" and data["nfc_restores_original"] is True


def test_real_queries_are_nfc_so_a_separate_nfc_condition_would_be_a_no_op():
    for qid, q in _real_queries().items():
        assert unicodedata.is_normalized("NFC", q["vi"]), qid
        assert vp.to_nfc(vp.to_nfd(q["vi"])) == q["vi"], qid


def test_check_cli_passes_on_real_files(capsys):
    assert vp.main(["check", "--labels", str(ROOT / vp.LABELS), "--absent", str(ROOT / vp.ABSENT),
                    "--file", str(FILE)]) == 0
    out = capsys.readouterr().out
    assert "nfd: 80" in out and "nodiac: 80" in out and "seg: 80" in out


# -------------------------------------------------- nối vào benchmark (--query-variant)
def _fake_report():
    block = {"dev": {"n": 0}}
    return {"status": "EXPLORATORY_DEV", "keyframe": {"by_split": block},
            "temporal": {"summary": block}, "presence": block}


def _bench_args(*extra):
    return ["--split", "dev", "--labels", str(ROOT / vp.LABELS), "--absent", str(ROOT / vp.ABSENT),
            "--query-variants-file", str(FILE), "--output", "ignored.json", *extra]


def test_benchmark_passes_variant_texts_and_provenance_to_run(monkeypatch):
    captured = {}
    monkeypatch.setattr(benchmark, "run_benchmark",
                        lambda *a, **k: captured.update(k) or _fake_report())
    assert benchmark.main(_bench_args("--query-variant", "nodiac")) == 0
    override, condition = captured["query_override"], captured["query_condition"]
    queries = _real_queries()
    assert set(override) == set(queries)
    assert all(override[q] == vp.strip_diacritics(queries[q]["vi"]) for q in queries)
    assert condition["variant"] == "nodiac" and condition["source"] == "vi"
    assert condition["n_changed_vs_original"] == 80


def test_benchmark_without_variant_keeps_original_vietnamese(monkeypatch):
    captured = {}
    monkeypatch.setattr(benchmark, "run_benchmark",
                        lambda *a, **k: captured.update(k) or _fake_report())
    assert benchmark.main(_bench_args()) == 0
    assert captured["query_override"] is None and captured["query_condition"] is None


def test_benchmark_refuses_variant_combined_with_a_translation(monkeypatch):
    monkeypatch.setattr(benchmark, "run_benchmark", lambda *a, **k: _fake_report())
    with pytest.raises(SystemExit):
        benchmark.main(_bench_args("--query-variant", "seg", "--query-source", "en-machine"))


def test_benchmark_stops_on_a_stale_variants_file(monkeypatch, tmp_path):
    data = json.loads(FILE.read_text(encoding="utf-8"))
    first = next(iter(data["queries"]))
    data["queries"][first]["vi"] = "Câu đã bị đổi sau khi tính biến thể"
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(benchmark, "run_benchmark",
                        lambda *a, **k: pytest.fail("không được chạy với file biến thể lỗi thời"))
    with pytest.raises(SystemExit):
        benchmark.main(["--split", "dev", "--labels", str(ROOT / vp.LABELS),
                        "--absent", str(ROOT / vp.ABSENT), "--query-variant", "nfd",
                        "--query-variants-file", str(stale), "--output", "ignored.json"])
