"""Test nhánh dịch Việt→Anh (evaluation.translate_queries) và nối vào benchmark."""
import json

import pytest

from evaluation import translate_queries as tq
from evaluation.corpus_v2_benchmark import query_text

META = {"model": {"id": "fake/mt", "revision": "abc"}, "generation": {}, "created_at": "t"}


def _rows():
    labels = [{"query_id": "q1", "query": "Người phụ nữ uống nước", "split": "dev"},
              {"query_id": "q2", "query": "Chiếc cốc màu trắng", "split": "test"}]
    absent = [{"query_id": "a1", "query": "Người đó dùng đũa", "split": "dev"}]
    return labels, absent


class FakeMT:
    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [f"EN({t})" for t in texts]


def test_collect_queries_rejects_duplicate_ids():
    labels, _ = _rows()
    with pytest.raises(ValueError, match="trùng"):
        tq.collect_queries(labels, labels)


def test_build_translates_everything_first_time():
    queries = tq.collect_queries(*_rows())
    mt = FakeMT()
    data = tq.build_translation_file(queries, mt, meta=META)
    assert len(mt.calls) == 1 and len(mt.calls[0]) == 3
    assert data["translations"]["q1"]["en_machine"] == "EN(Người phụ nữ uống nước)"
    assert data["translations"]["q1"]["en_reviewed"] is None
    assert data["n_translated_this_run"] == 3 and data["input_sha256"]


def test_rerun_translates_only_changed_and_keeps_human_edits():
    queries = tq.collect_queries(*_rows())
    first = tq.build_translation_file(queries, FakeMT(), meta=META)
    first["translations"]["q1"]["en_reviewed"] = "The woman drinks water"
    queries["q2"]["vi"] = "Chiếc cốc trắng đặt trên bàn"   # nhãn được sửa sau review
    mt = FakeMT()
    second = tq.build_translation_file(queries, mt, meta=META, existing=first)
    assert mt.calls == [["Chiếc cốc trắng đặt trên bàn"]]      # chỉ dịch câu đã đổi
    assert second["translations"]["q1"]["en_reviewed"] == "The woman drinks water"
    assert second["translations"]["q2"]["en_machine"].startswith("EN(Chiếc cốc trắng")


def test_rerun_keeps_review_log_and_drops_removed_queries():
    queries = tq.collect_queries(*_rows())
    first = tq.build_translation_file(queries, FakeMT(), meta=META)
    first["review_log"] = [{"reviewer": "Claude (AI)", "date": "2026-12-18", "n_changed": 3}]
    del queries["q2"]                                   # nhãn bị loại sau review
    second = tq.build_translation_file(queries, FakeMT(), meta=META, existing=first)
    assert second["review_log"] == first["review_log"]
    assert "q2" not in second["translations"]
    second["review_log"].append({"reviewer": "X"})      # không dùng chung list với bản cũ
    assert len(first["review_log"]) == 1


def test_translator_count_mismatch_and_empty_are_errors():
    queries = tq.collect_queries(*_rows())
    with pytest.raises(ValueError, match="số bản dịch"):
        tq.build_translation_file(queries, lambda t: ["x"], meta=META)
    with pytest.raises(ValueError, match="rỗng"):
        tq.build_translation_file(queries, lambda t: ["  "] * len(t), meta=META)


def _saved(tmp_path, reviewed=None):
    queries = tq.collect_queries(*_rows())
    data = tq.build_translation_file(queries, FakeMT(), meta=META)
    if reviewed:
        data["translations"]["q1"]["en_reviewed"] = reviewed
    path = tmp_path / "en.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path, queries


def test_load_machine_and_reviewed_sources(tmp_path):
    path, queries = _saved(tmp_path, reviewed="The woman drinks water")
    machine, info = tq.load_translations(path, queries, "en-machine")
    assert machine["q1"] == "EN(Người phụ nữ uống nước)" and info["n_reviewed_edits"] == 0
    reviewed, info = tq.load_translations(path, queries, "en-reviewed")
    assert reviewed["q1"] == "The woman drinks water"
    assert reviewed["q2"] == "EN(Chiếc cốc màu trắng)"   # chưa sửa -> lấy bản máy
    assert info["n_reviewed_edits"] == 1 and len(info["translations_sha256"]) == 64
    assert info["model"] == META["model"]


def test_load_detects_stale_and_missing_translations(tmp_path):
    path, queries = _saved(tmp_path)
    queries["q1"]["vi"] = "Người phụ nữ uống nước lọc"
    with pytest.raises(tq.StaleTranslationError, match="đã đổi"):
        tq.load_translations(path, queries, "en-machine")
    queries["q1"]["vi"] = "Người phụ nữ uống nước"
    queries["new"] = {"vi": "Câu mới", "split": "dev"}
    with pytest.raises(tq.StaleTranslationError, match="chưa có bản dịch"):
        tq.load_translations(path, queries, "en-machine")
    with pytest.raises(ValueError, match="không hợp lệ"):
        tq.load_translations(path, queries, "vi")


def test_import_reviewed_only_counts_real_edits():
    queries = tq.collect_queries(*_rows())
    data = tq.build_translation_file(queries, FakeMT(), meta=META)
    rows = [{"query_id": "q1", "en_reviewed": "The woman drinks water"},
            {"query_id": "q2", "en_reviewed": data["translations"]["q2"]["en_machine"]},
            {"query_id": "a1", "en_reviewed": ""}]
    data, changed = tq.import_reviewed(data, rows)
    assert changed == 1                                  # chỉ q1 khác bản máy
    assert data["translations"]["q1"]["en_reviewed"] == "The woman drinks water"
    assert data["translations"]["q2"]["en_reviewed"] is None   # giống bản máy: không tính sửa
    with pytest.raises(ValueError, match="không có trong file"):
        tq.import_reviewed(data, [{"query_id": "zzz", "en_reviewed": "x"}])


def test_review_log_records_who_reviewed_and_reaches_benchmark_info(tmp_path):
    queries = tq.collect_queries(*_rows())
    data = tq.build_translation_file(queries, FakeMT(), meta=META)
    rows = [{"query_id": "q1", "en_reviewed": "The woman drinks water"}]
    data, _ = tq.import_reviewed(data, rows, reviewer="Claude (AI)", reviewed_at="2026-12-20")
    data, _ = tq.import_reviewed(data, rows, reviewer="Thành viên thật", reviewed_at="2026-12-21")
    assert [e["reviewer"] for e in data["review_log"]] == ["Claude (AI)", "Thành viên thật"]
    path = tmp_path / "en.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    _, info = tq.load_translations(path, queries, "en-reviewed")
    assert info["review_log"][0]["reviewer"] == "Claude (AI)"


def test_cli_translate_roundtrip_with_csv(tmp_path, monkeypatch):
    labels, absent = _rows()
    (tmp_path / "l.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "a.json").write_text(json.dumps(absent, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(tq, "make_marian_translator", lambda *a, **k: FakeMT())
    out = tmp_path / "en.json"
    base = ["--out", str(out)]
    assert tq.main(["translate", *base, "--labels", str(tmp_path / "l.json"),
                    "--absent", str(tmp_path / "a.json")]) == 0
    csv_path = tmp_path / "t.csv"
    assert tq.main(["export-csv", *base, "--csv", str(csv_path)]) == 0
    rows = tq.read_csv(csv_path)
    assert {r["query_id"] for r in rows} == {"q1", "q2", "a1"}
    rows[0]["en_reviewed"] = "Corrected"
    tq.write_csv(csv_path, tq.CSV_FIELDS, rows)
    with pytest.raises(SystemExit) as refused:          # bắt buộc khai báo người sửa
        tq.main(["import-csv", *base, "--csv", str(csv_path)])
    assert refused.value.code == 2
    assert tq.main(["import-csv", *base, "--csv", str(csv_path),
                    "--reviewer", "Người Test", "--reviewed-at", "2026-12-20"]) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["review_log"] == [{"reviewer": "Người Test", "date": "2026-12-20",
                                    "n_changed": 1}]
    assert sum(1 for e in saved["translations"].values() if e["en_reviewed"]) == 1
    # chạy translate lần hai: không cần nạp model, giữ nguyên bản sửa
    monkeypatch.setattr(tq, "make_marian_translator",
                        lambda *a, **k: pytest.fail("không được nạp model lại"))
    assert tq.main(["translate", *base, "--labels", str(tmp_path / "l.json"),
                    "--absent", str(tmp_path / "a.json")]) == 0
    again = json.loads(out.read_text(encoding="utf-8"))
    assert again["n_translated_this_run"] == 0
    assert sum(1 for e in again["translations"].values() if e["en_reviewed"]) == 1


def test_cli_refuses_to_mix_models_in_one_file(tmp_path):
    labels, absent = _rows()
    (tmp_path / "l.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "a.json").write_text(json.dumps(absent, ensure_ascii=False), encoding="utf-8")
    queries = tq.collect_queries(labels, absent)
    out = tmp_path / "en.json"
    out.write_text(json.dumps(tq.build_translation_file(queries, FakeMT(), meta=META),
                              ensure_ascii=False), encoding="utf-8")
    assert tq.main(["translate", "--out", str(out), "--labels", str(tmp_path / "l.json"),
                    "--absent", str(tmp_path / "a.json")]) == 2


# ------------------------------------------------------- nối vào benchmark
def test_benchmark_query_text_default_and_override():
    label = {"query_id": "q1", "query": "Truy vấn Việt"}
    assert query_text(label, None) == "Truy vấn Việt"
    assert query_text(label, {"q1": "English query"}) == "English query"
    with pytest.raises(ValueError, match="thiếu truy vấn"):
        query_text(label, {"other": "x"})
