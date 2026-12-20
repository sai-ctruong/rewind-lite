"""Test gắn loại truy vấn và bảng lỗi theo loại (evaluation.query_types, error_by_type)."""
import json

import pytest

from evaluation import compare_runs as cr
from evaluation import error_by_type as ebt
from evaluation import query_types as qt
from evaluation.label_review import ReviewError


def _label(qid, split="dev"):
    return {"query_id": qid, "video_id": "video_1", "query": f"câu {qid}", "split": split}


def _draft(qid, types="0", conf="chac", note=""):
    return {"query_id": qid, "ai_types": types, "ai_confidence": conf, "ai_note": note}


def _review(rows):
    return qt.build_review_rows([_label(r["query_id"]) for r in rows], rows)


# ------------------------------------------------------------------ query_types
def test_review_rows_join_labels_and_blank_human_columns():
    rows = qt.build_review_rows([_label("b"), _label("a", "test")],
                                [_draft("a", "T;K"), _draft("b", "0", "mo_ho", "ghi chú")])
    assert [r["query_id"] for r in rows] == ["b", "a"]          # dev trước test
    assert rows[0]["human_types"] == "" and rows[0]["ai_confidence"] == "mo_ho"
    assert rows[1]["query"] == "câu a"


@pytest.mark.parametrize("draft, message", [
    ([_draft("a")], "thiếu"),
    ([_draft("a"), _draft("b"), _draft("z")], "thừa"),
    ([_draft("a", ""), _draft("b")], "chưa có ai_types"),
    ([_draft("a", "X"), _draft("b")], "không hợp lệ"),
    ([_draft("a", conf="vua"), _draft("b")], "ai_confidence"),
])
def test_bad_draft_is_rejected(draft, message):
    with pytest.raises(ReviewError, match=message):
        qt.build_review_rows([_label("a"), _label("b")], draft)


def test_without_human_input_everything_is_marked_unverified_ai_draft():
    data = qt.build_types_file(_review([_draft("a", "T;N"), _draft("b", "0")]))
    assert data["status"] == "ai_draft_unverified" and data["reviewer"] is None
    assert data["types"]["a"] == {"split": "dev", "types": ["temporal_cue", "multi_entity"],
                                  "source": "ai_draft", "ai_types": ["temporal_cue", "multi_entity"],
                                  "ai_confidence": "chac"}
    assert data["types"]["b"]["types"] == [] and data["n_human"] == 0


def test_human_types_override_draft_and_need_a_reviewer_name():
    rows = _review([_draft("a", "T"), _draft("b", "K"), _draft("c", "N")])
    rows[0]["human_types"] = "K;N"        # đổi
    rows[1]["human_types"] = "0"           # '0' = người xác nhận không có loại nào
    with pytest.raises(ReviewError, match="reviewer"):
        qt.build_types_file(rows)
    data = qt.build_types_file(rows, reviewer="Người Thật", reviewed_at="2026-12-20")
    assert data["types"]["a"]["types"] == ["spatial_relation", "multi_entity"]
    assert data["types"]["a"]["source"] == "human" and data["types"]["a"]["ai_types"] == ["temporal_cue"]
    assert data["types"]["b"]["types"] == [] and data["types"]["c"]["source"] == "ai_draft"
    assert data["status"] == "partially_human_verified" and data["reviewer"] == "Người Thật"
    assert (data["n_human"], data["n_ai_draft"], data["n_changed_by_human"]) == (2, 1, 2)
    rows[2]["human_types"] = "N"
    assert qt.build_types_file(rows, reviewer="X")["status"] == "human_verified"


def test_human_note_is_carried_into_types_file_only_when_present():
    rows = _review([_draft("a", "K"), _draft("b", "0")])
    rows[0]["human_types"], rows[0]["human_note"] = "K;N", " Ban đầu K, sửa ngày X "
    rows[1]["human_types"] = "0"
    data = qt.build_types_file(rows, reviewer="R")
    assert data["types"]["a"]["human_note"] == "Ban đầu K, sửa ngày X"
    assert "human_note" not in data["types"]["b"]


def test_load_type_groups_maps_empty_to_no_type_label(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(qt.build_types_file(
        _review([_draft("a", "K"), _draft("b", "0")]))), encoding="utf-8")
    assert qt.load_type_groups(path) == {"a": ["spatial_relation"], "b": ["(không loại nào)"]}


def test_cli_export_build_roundtrip_and_never_overwrites_human_work(tmp_path, capsys):
    labels = tmp_path / "l.json"
    labels.write_text(json.dumps([_label("a"), _label("b")]), encoding="utf-8")
    draft, review, out = tmp_path / "d.csv", tmp_path / "r.csv", tmp_path / "t.json"
    qt.write_csv(draft, qt.DRAFT_FIELDS, [_draft("a", "K;N"), _draft("b", "T", "mo_ho")])
    assert qt.main(["export", "--labels", str(labels), "--draft", str(draft),
                    "--out", str(review)]) == 0
    assert "1 dòng đánh dấu mơ hồ" in capsys.readouterr().out
    # Mặc định dùng ';' để Excel tiếng Việt tự chia cột; giá trị 'K;N' phải được đặt trong ngoặc kép.
    first = review.read_text(encoding="utf-8-sig").splitlines()
    assert first[0].startswith("query_id;split;video_id;")
    assert ';"K;N";' in first[1]
    rows = qt.read_csv(review)
    assert rows[0]["ai_types"] == "K;N"
    rows[0]["human_types"] = "K"
    qt.write_csv(review, qt.REVIEW_FIELDS, rows)
    assert qt.main(["export", "--labels", str(labels), "--draft", str(draft),
                    "--out", str(review)]) == 2                      # không ghi đè
    assert qt.read_csv(review)[0]["human_types"] == "K"
    comma = tmp_path / "comma.csv"
    assert qt.main(["export", "--labels", str(labels), "--draft", str(draft), "--out", str(comma),
                    "--delimiter", ","]) == 0
    assert comma.read_text(encoding="utf-8-sig").startswith("query_id,split,video_id,")
    comma_rows = qt.read_csv(comma)
    assert [r["ai_types"] for r in comma_rows] == ["K;N", "T"]          # đọc lại được cả hai dấu tách
    assert [r["human_types"] for r in comma_rows] == ["", ""]
    assert qt.main(["build", "--review", str(review), "--out", str(out),
                    "--reviewer", "R"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["types"]["a"]["types"] == ["spatial_relation"]
    assert qt.main(["build", "--review", str(review), "--out", str(out)]) == 2   # thiếu tên


def test_compare_runs_accepts_types_file(tmp_path, capsys):
    types = tmp_path / "t.json"
    types.write_text(json.dumps(qt.build_types_file(
        _review([_draft("q1", "K"), _draft("q2", "T")]))), encoding="utf-8")

    def report(h1):
        return {"input_sha256": {"manifest": "m", "labels": "l", "absent": "a"},
                "config": {"split": "dev"},
                "keyframe": {"per_query": [{"query_id": q, "split": "dev", "hit@1": h1[q],
                                            "hit@5": 1} for q in h1]},
                "temporal": {"per_query": [{"query_id": q, "split": "dev", "r@1_tiou_0.5": 0,
                                            "r@5_tiou_0.5": 0, "r@5_tiou_0.3": 0, "miou": 0.0}
                                           for q in h1]}}
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(report({"q1": 0, "q2": 0})), encoding="utf-8")
    pb.write_text(json.dumps(report({"q1": 1, "q2": 0})), encoding="utf-8")
    assert cr.main([str(pa), str(pb), "--types-file", str(types)]) == 0
    out = capsys.readouterr().out
    assert "Nhóm: spatial_relation" in out and "Nhóm: temporal_cue" in out


# ------------------------------------------------------------------ error_by_type
def _rep(hit5, r53, split_of=None, category=None, windows=None):
    split_of = split_of or {q: "dev" for q in hit5}
    return {"keyframe": {"per_query": [{"query_id": q, "split": split_of[q], "hit@1": 0,
                                        "hit@5": hit5[q],
                                        "category": (category or {}).get(q, "action"),
                                        "time_windows": (windows or {}).get(q, [[0, 3]])}
                                       for q in hit5]},
            "temporal": {"per_query": [{"query_id": q, "split": split_of[q],
                                        "r@1_tiou_0.5": 0, "r@5_tiou_0.5": 0,
                                        "r@5_tiou_0.3": r53[q], "miou": 0.5 * r53[q]}
                                       for q in hit5]}}


def test_group_table_counts_overlapping_groups_and_lists_failures():
    groups = {"q1": ["temporal_cue", "multi_entity"], "q2": ["multi_entity"],
              "q3": ["(không loại nào)"], "q4": ["temporal_cue"]}
    a = _rep({"q1": 1, "q2": 0, "q3": 1, "q4": 0}, {"q1": 1, "q2": 1, "q3": 0, "q4": 0})
    b = _rep({"q1": 1, "q2": 1, "q3": 1, "q4": 1}, {"q1": 0, "q2": 0, "q3": 0, "q4": 0})
    t = ebt.group_table({"A": a, "B": b}, groups)
    assert t["groups"][ebt.ALL]["n"] == 4
    assert t["groups"]["temporal_cue"]["n"] == 2 and t["groups"]["multi_entity"]["n"] == 2
    assert t["groups"]["multi_entity"]["conditions"]["A"]["keyframe_hit@5"]["correct"] == 1
    assert t["groups"]["multi_entity"]["conditions"]["B"]["keyframe_hit@5"]["correct"] == 2
    assert t["groups"]["temporal_cue"]["conditions"]["A"]["miou"] == pytest.approx(0.25)
    assert t["failures"]["multi_entity"]["keyframe_hit@5"] == ["q2"]      # của điều kiện đầu (A)
    lo, hi = t["groups"][ebt.ALL]["conditions"]["A"]["keyframe_hit@5"]["ci95"]
    assert lo < 0.5 < hi
    md = ebt.to_markdown(t)
    assert "| temporal_cue | 2 |" in md and "chỉ là mô tả" in md.lower()


def test_group_table_filters_split_and_rejects_untyped_or_mismatched_queries():
    split_of = {"q1": "dev", "q2": "test"}
    rep = _rep({"q1": 1, "q2": 1}, {"q1": 1, "q2": 1}, split_of)
    t = ebt.group_table({"A": rep}, {"q1": ["temporal_cue"]}, split="dev")
    assert t["groups"][ebt.ALL]["n"] == 1                       # q2 (test) không bị đụng tới
    with pytest.raises(ValueError, match="chưa có loại"):
        ebt.group_table({"A": rep}, {}, split="dev")
    other = _rep({"q1": 1}, {"q1": 1})
    with pytest.raises(ValueError, match="bộ truy vấn khác"):
        ebt.group_table({"A": _rep({"q1": 1, "q3": 1}, {"q1": 1, "q3": 1}), "B": other},
                        {"q1": ["temporal_cue"], "q3": ["temporal_cue"]})


def test_cli_reports_types_status_and_writes_json(tmp_path, capsys):
    types = tmp_path / "t.json"
    types.write_text(json.dumps(qt.build_types_file(
        _review([_draft("q1", "K"), _draft("q2", "0")]))), encoding="utf-8")
    rp = tmp_path / "a.json"
    rp.write_text(json.dumps(_rep({"q1": 1, "q2": 0}, {"q1": 1, "q2": 0})), encoding="utf-8")
    out = tmp_path / "o.json"
    assert ebt.main(["--report", f"vi={rp}", "--types", str(types), "--output", str(out)]) == 0
    text = capsys.readouterr().out
    assert "ai_draft_unverified" in text and "spatial_relation" in text
    assert json.loads(out.read_text(encoding="utf-8"))["types_status"] == "ai_draft_unverified"
    md = tmp_path / "sub" / "o.md"
    assert ebt.main(["--report", f"vi={rp}", "--types", str(types), "--markdown", str(md)]) == 0
    written = md.read_text(encoding="utf-8")
    assert "ai_draft_unverified" in written and "spatial_relation" in written
    assert ebt.main(["--report", "khong-co-dau-bang", "--types", str(types)]) == 2


def test_window_length_stats_and_category_filter():
    groups = {"q1": ["temporal_cue"], "q2": ["spatial_relation"], "q3": ["spatial_relation"]}
    windows = {"q1": [[0, 2]], "q2": [[0, 8], [20, 24]], "q3": [[0, 15]]}
    category = {"q1": "action", "q2": "object", "q3": "object"}
    rep = _rep({"q1": 0, "q2": 1, "q3": 1}, {"q1": 0, "q2": 0, "q3": 1},
               category=category, windows=windows)
    full = ebt.group_table({"A": rep}, groups)
    assert full["groups"]["spatial_relation"]["window_seconds_median"] == pytest.approx(13.5)
    assert full["groups"]["temporal_cue"]["window_seconds_median"] == pytest.approx(2.0)
    bins = full["by_window_length"]
    assert bins["dưới 5 s"]["n"] == 1 and bins["từ 10 s"]["n"] == 2        # q2 = 12 s tổng
    assert bins["từ 10 s"]["keyframe_hit@5"] == 2 and bins["dưới 5 s"]["keyframe_hit@5"] == 0
    only = ebt.group_table({"A": rep}, groups, category="object")
    assert only["category"] == "object" and only["groups"][ebt.ALL]["n"] == 2
    assert "temporal_cue" not in only["groups"]
    assert "chỉ category `object`" in ebt.to_markdown(only)
    with pytest.raises(ValueError, match="không có truy vấn"):
        ebt.group_table({"A": rep}, groups, category="khong-co")


# ------------------------------------------------------------------ rq2_run (một lệnh)
def test_rq2_run_builds_types_and_writes_both_tables(tmp_path, capsys):
    from evaluation import rq2_run
    review = tmp_path / "review.csv"
    rows = _review([_draft("q1", "K;N"), _draft("q2", "0")])
    rows[0]["human_types"] = "K+N"          # người điền độc lập, dùng dấu cộng
    rows[1]["human_types"] = "0"
    qt.write_csv(review, qt.REVIEW_FIELDS, rows, delimiter=";")
    results = tmp_path / "results"
    results.mkdir()
    for _name, filename in rq2_run.CONDITIONS:
        (results / filename).write_text(
            json.dumps(_rep({"q1": 1, "q2": 0}, {"q1": 1, "q2": 0})), encoding="utf-8")
    types = tmp_path / "types.json"
    args = ["--reviewer", "Người Thật", "--review", str(review), "--types", str(types),
            "--results-dir", str(results)]
    assert rq2_run.main(args) == 0
    data = json.loads(types.read_text(encoding="utf-8"))
    assert data["status"] == "human_verified" and data["reviewer"] == "Người Thật"
    assert data["types"]["q1"]["types"] == ["spatial_relation", "multi_entity"]
    for stem in ("rq2-dev-by-query-type", "rq2-dev-action-only-by-query-type"):
        assert json.loads((results / f"{stem}.json").read_text(encoding="utf-8"))["types_status"] \
            == "human_verified"
        assert "spatial_relation" in (results / f"{stem}.md").read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert "human_verified" in out and "| Loại |" not in out        # --quiet: không in bảng dài


def test_rq2_run_stops_when_a_report_is_missing(tmp_path, capsys):
    from evaluation import rq2_run
    review = tmp_path / "review.csv"
    rows = _review([_draft("q1", "K")])
    rows[0]["human_types"] = "K"
    qt.write_csv(review, qt.REVIEW_FIELDS, rows)
    code = rq2_run.main(["--reviewer", "R", "--review", str(review),
                         "--types", str(tmp_path / "t.json"), "--results-dir", str(tmp_path)])
    assert code == 2 and "không thấy báo cáo" in capsys.readouterr().err
