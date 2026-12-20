"""Test áp dụng review của một người (evaluation.apply_single_review)."""
import json

import pytest

from evaluation import apply_single_review as asr
from evaluation.label_review import ReviewError


def _label(qid, query="Người phụ nữ cầm cốc", windows=((10, 20),), split="dev"):
    return {"query_id": qid, "video_id": "video_1", "query": query,
            "time_windows": [list(w) for w in windows], "category": "action",
            "split": split, "language": "vi", "paraphrase_group": qid,
            "annotator": "Codex", "review_status": "verified",
            "reviewer": "Codex visual review (not independent)",
            "reviewed_at": "2026-11-19", "review_method": "16 frames"}


def _absent(qid):
    row = _label(qid, "Người đó dùng đũa", windows=())
    row["expected_presence"] = "absent"
    return row


def _rv(qid, verdict="", fq="", fw="", note=""):
    return {"query_id": qid, "huy_verdict": verdict, "huy_fixed_query": fq,
            "huy_fixed_windows": fw, "huy_note": note}


def _run(labels, absent, rows, **kw):
    return asr.apply_single_review(labels, absent, rows, reviewer="R",
                                   reviewed_at="2026-12-19", **kw)


def _by_id(rows):
    return {r["query_id"]: r for r in rows}


def test_ok_keeps_label_and_records_reviewer():
    out = _run([_label("a")], [], [_rv("a", "OK")])
    row = out["labels"][0]
    assert row["query"] == "Người phụ nữ cầm cốc" and row["time_windows"] == [[10, 20]]
    assert row["reviewer"] == "R (human review, single reviewer)"
    assert row["review_status"] == "verified" and row["reviewed_at"] == "2026-12-19"
    assert row["previous_review"]["reviewer"] == "Codex visual review (not independent)"
    assert row["human_review"]["status"] == "reviewed"
    assert "original_query" not in row
    assert "không phải review kép" in row["review_method"]


def test_sua_replaces_query_and_windows_and_keeps_history():
    out = _run([_label("a", windows=((26, 29), (40, 45)))], [],
               [_rv("a", "SUA", fq="Người phụ nữ cầm cốc nâu", fw="[27,30]; [41, 46.5]")])
    row = out["labels"][0]
    assert row["query"] == "Người phụ nữ cầm cốc nâu"
    assert row["time_windows"] == [[27, 30], [41, 46.5]]
    assert row["original_query"] == "Người phụ nữ cầm cốc"
    assert row["original_time_windows"] == [[26, 29], [40, 45]]
    log = out["log"][0]
    assert log["outcome"] == "modified" and log["translation_stale"] == "yes"


def test_sua_window_only_does_not_make_translation_stale():
    out = _run([_label("a")], [], [_rv("a", "SUA", fw="[12, 18]")])
    assert out["labels"][0]["time_windows"] == [[12, 18]]
    assert out["log"][0]["translation_stale"] == "no"
    assert out["summary"]["translation_stale"] == []


def test_fixed_query_first_letter_is_capitalised():
    out = _run([_label("a")], [], [_rv("a", "SUA", fq="người phụ nữ đọc báo")])
    assert out["labels"][0]["query"] == "Người phụ nữ đọc báo"


def test_sai_is_excluded_but_kept_in_log():
    out = _run([_label("a"), _label("b")], [], [_rv("a", "SAI"), _rv("b", "OK")])
    assert [r["query_id"] for r in out["labels"]] == ["b"]
    log = _by_id(out["log"])["a"]
    assert log["outcome"] == "excluded" and log["applied_query"] == ""
    assert out["summary"]["excluded"] == ["a"]


def test_blank_with_fix_is_treated_as_sua_and_human_reviewed():
    out = _run([_label("a", "bát")], [], [_rv("a", "", fq="Người ăn từ đĩa")])
    row = out["labels"][0]
    assert row["query"] == "Người ăn từ đĩa"
    assert row["human_review"]["status"] == "reviewed"
    assert out["summary"]["inferred_sua_from_fix"] == ["a"]


def test_blank_without_fix_stays_ok_but_is_not_claimed_as_human_reviewed():
    original = _label("a")
    out = _run([original], [], [_rv("a", "")])
    row = out["labels"][0]
    assert row["human_review"] == {
        "status": "not_reviewed_default_ok", "reviewer": None, "verdict": "OK",
        "disagrees_with_ai_prereview": None, "needs_recheck": False,
        "recheck_reason": ""}
    # thông tin review cũ (Codex) giữ nguyên, không bị gán cho người
    assert row["reviewer"] == original["reviewer"]
    assert row["reviewed_at"] == original["reviewed_at"]
    assert "previous_review" not in row
    assert out["summary"]["not_human_reviewed_default_ok"] == ["a"]
    assert out["log"][0]["human_reviewed"] == "no"


def test_absent_rows_are_reviewed_and_cannot_get_windows():
    out = _run([], [_absent("x"), _absent("y")], [_rv("x", "OK"), _rv("y", "SAI")])
    assert [r["query_id"] for r in out["absent"]] == ["x"]
    assert out["absent"][0]["time_windows"] == []
    with pytest.raises(ReviewError, match="vắng mặt"):
        _run([], [_absent("x")], [_rv("x", "SUA", fw="[1, 2]")])


def test_disagreement_with_ai_and_recheck_flags():
    ai = [{"query_id": "a", "ai_verdict": "OK", "ai_note": "n1"},
          {"query_id": "b", "ai_verdict": "SUA", "ai_note": "n2"}]
    out = _run([_label("a"), _label("b")], [],
               [_rv("a", "SAI"), _rv("b", "SUA", fq="Câu mới")],
               ai_rows=ai, recheck=[{"query_id": "b", "reason": "cửa sổ rộng"}])
    log = _by_id(out["log"])
    assert log["a"]["disagrees_with_ai"] == "yes" and log["b"]["disagrees_with_ai"] == "no"
    assert log["b"]["needs_recheck"] == "yes" and log["b"]["recheck_reason"] == "cửa sổ rộng"
    assert out["summary"]["disagrees_with_ai"] == ["a"]
    assert out["summary"]["needs_recheck"] == ["b"]
    assert _by_id(out["labels"])["b"]["human_review"]["needs_recheck"] is True


def test_ai_columns_are_not_read_as_human_columns():
    row = {"query_id": "a", "ai_verdict": "SAI", "huy_verdict": "OK"}
    out = _run([_label("a")], [], [row])
    assert out["log"][0]["human_verdict"] == "OK"


@pytest.mark.parametrize("rows, message", [
    ([_rv("a", "OK")], "thiếu"),                              # thiếu nhãn b
    ([_rv("a", "OK"), _rv("b", "OK"), _rv("z", "OK")], "thừa"),
    ([_rv("a", "OK"), _rv("a", "OK"), _rv("b", "OK")], "hai lần"),
    ([_rv("a", "OK"), _rv("b", "TOT")], "không hợp lệ"),
    ([_rv("a", "OK"), _rv("b", "SUA", fw="[5, 3]")], "không hợp lệ"),
])
def test_bad_review_file_is_rejected(rows, message):
    with pytest.raises(ReviewError, match=message):
        _run([_label("a"), _label("b")], [], rows)


def test_independence_note_is_written_into_method():
    out = _run([_label("a")], [], [_rv("a", "OK")], independence_note="có đối chiếu sau")
    assert out["labels"][0]["review_method"].endswith("có đối chiếu sau.")


def test_summary_counts_per_split():
    labels = [_label("a"), _label("b", split="test"), _label("c", split="test")]
    out = _run(labels, [_absent("x")],
               [_rv("a", "OK"), _rv("b", "SAI"), _rv("c", "SUA", fq="Mới"), _rv("x", "OK")])
    s = out["summary"]["per_split"]
    assert s["dev"] == {"n_input": 2, "n_present_kept": 1, "n_absent_kept": 1,
                        "n_modified": 0, "n_excluded": 0, "n_not_human_reviewed": 0}
    assert s["test"]["n_excluded"] == 1 and s["test"]["n_modified"] == 1


def test_cli_writes_all_outputs_and_leaves_inputs_untouched(tmp_path, capsys):
    labels_p, absent_p = tmp_path / "l.json", tmp_path / "a.json"
    labels_p.write_text(json.dumps([_label("a"), _label("b")], ensure_ascii=False),
                        encoding="utf-8")
    absent_p.write_text(json.dumps([_absent("x")], ensure_ascii=False), encoding="utf-8")
    before = labels_p.read_text(encoding="utf-8")
    review = tmp_path / "r.csv"
    review.write_text("query_id,huy_verdict,huy_fixed_query,huy_fixed_windows,huy_note\n"
                      "a,OK,,,\nb,SUA,Câu mới,\"[1, 2]\",ghi chú\nx,OK,,,\n",
                      encoding="utf-8-sig")
    out = tmp_path / "out"
    code = asr.main(["--review", str(review), "--reviewer", "R", "--labels", str(labels_p),
                     "--absent", str(absent_p),
                     "--out-labels", str(out / "l.json"), "--out-absent", str(out / "a.json"),
                     "--out-log", str(out / "log.csv"), "--out-summary", str(out / "s.json")])
    assert code == 0
    assert labels_p.read_text(encoding="utf-8") == before
    new = json.loads((out / "l.json").read_text(encoding="utf-8"))
    assert new[1]["query"] == "Câu mới" and new[1]["time_windows"] == [[1, 2]]
    assert len((out / "log.csv").read_text(encoding="utf-8-sig").splitlines()) == 4
    assert json.loads((out / "s.json").read_text(encoding="utf-8"))["modified"] == ["b"]


def test_cli_reports_error_without_traceback(tmp_path, capsys):
    labels_p, absent_p = tmp_path / "l.json", tmp_path / "a.json"
    labels_p.write_text(json.dumps([_label("a")]), encoding="utf-8")
    absent_p.write_text("[]", encoding="utf-8")
    review = tmp_path / "r.csv"
    review.write_text("query_id,huy_verdict\nz,OK\n", encoding="utf-8")
    code = asr.main(["--review", str(review), "--reviewer", "R", "--labels", str(labels_p),
                     "--absent", str(absent_p), "--out-labels", str(tmp_path / "o.json")])
    assert code == 2 and "LỖI" in capsys.readouterr().err
