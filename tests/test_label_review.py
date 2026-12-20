"""Test quy trình review nhãn bởi người (evaluation.label_review)."""
import json

import pytest

from evaluation import label_review as lr


def _label(qid, video="video_1", query="Người phụ nữ cầm cốc", windows=((10, 20),),
           split="dev", category="action"):
    return {"query_id": qid, "video_id": video, "query": query,
            "time_windows": [list(w) for w in windows], "category": category,
            "split": split, "language": "vi", "paraphrase_group": qid,
            "annotator": "Codex", "review_status": "verified",
            "reviewer": "Codex (not independent)", "reviewed_at": "2026-11-19"}


def _absent(qid, video="video_1"):
    row = _label(qid, video, "Người đó dùng đũa", windows=())
    row["expected_presence"] = "absent"
    return row


def _row(qid, reviewer, verdict, types="0", fixed_query="", fixed_windows=""):
    return {"query_id": qid, "reviewer": reviewer, "verdict": verdict,
            "query_types": types, "fixed_query": fixed_query,
            "fixed_windows": fixed_windows}


# ------------------------------------------------------------------ gợi ý loại
@pytest.mark.parametrize("query,expected", [
    ("Người phụ nữ nâng cốc lên uống rồi đặt xuống", ["temporal_cue"]),
    ("Chiếc cốc nằm bên trái hộp ngũ cốc", ["spatial_relation"]),
    ("Người đàn ông bước tới cạnh người phụ nữ",
     ["spatial_relation", "multi_entity"]),
    ("Người phụ nữ áo đỏ uống nước", []),
    ("Cốc trong suốt đặt trên bàn", ["spatial_relation"]),  # 'trong suốt' không phải vị trí
])
def test_suggest_types(query, expected):
    assert lr.suggest_types(query) == expected


def test_suggest_types_is_unicode_normalization_safe():
    import unicodedata
    decomposed = unicodedata.normalize("NFD", "Người phụ nữ uống rồi đặt cốc xuống")
    assert "temporal_cue" in lr.suggest_types(decomposed)


def test_parse_types_codes_names_and_none():
    assert lr.parse_types("T;K") == {"temporal_cue", "spatial_relation"}
    assert lr.parse_types("t, n") == {"temporal_cue", "multi_entity"}
    assert lr.parse_types("spatial_relation") == {"spatial_relation"}
    assert lr.parse_types("0") == frozenset()
    assert lr.parse_types("") is None
    with pytest.raises(lr.ReviewError):
        lr.parse_types("X", query_id="q1")


def test_format_types_roundtrip():
    assert lr.format_types([]) == "0"
    assert lr.parse_types(lr.format_types(["spatial_relation", "temporal_cue"])) == {
        "temporal_cue", "spatial_relation"}


# ---------------------------------------------------------------- khoảng thời gian
def test_windows_roundtrip_and_formatting():
    assert lr.format_windows([[26, 29], [40.5, 45]]) == "[26, 29]; [40.5, 45]"
    assert lr.parse_windows("[26, 29]; [40.5, 45]") == [[26, 29], [40.5, 45]]
    assert lr.parse_windows("") is None


@pytest.mark.parametrize("bad", ["26-29", "[29, 26]", "[5, 5]", "[1, 5]; [3, 8]",
                                 "[1, 5] abc", "[-1, 4]"])
def test_parse_windows_rejects_invalid(bad):
    with pytest.raises(lr.ReviewError):
        lr.parse_windows(bad, query_id="q1")


# --------------------------------------------------------------------- xuất file
def test_assignment_gives_every_video_two_distinct_reviewers():
    videos = [f"video_{i}" for i in range(1, 8)]
    assignment = lr.assign_reviewers(videos, ["A", "B", "C"])
    assert all(a != b for a, b in assignment.values())
    loads = {name: sum(name in pair for pair in assignment.values())
             for name in "ABC"}
    assert max(loads.values()) - min(loads.values()) <= 1


def test_assignment_needs_two_reviewers():
    with pytest.raises(ValueError):
        lr.assign_reviewers(["video_1"], ["A"])
    with pytest.raises(ValueError):
        lr.assign_reviewers(["video_1"], ["A", "A"])


def test_build_review_rows_every_label_reviewed_twice():
    manifest = {"videos": [{"video_id": f"video_{i}", "path": f"x/video_{i}.mp4",
                            "duration_s": 60.0} for i in (1, 2, 3)]}
    labels = [_label("q1", "video_1"), _label("q2", "video_2"), _label("q3", "video_3")]
    absent = [_absent("a1", "video_2")]
    out = lr.build_review_rows(manifest, labels, absent, ["A", "B", "C"])
    counts = {}
    for rows in out.values():
        for row in rows:
            counts[row["query_id"]] = counts.get(row["query_id"], 0) + 1
            assert row["verdict"] == "" and row["reviewer"] in out
    assert counts == {"q1": 2, "q2": 2, "q3": 2, "a1": 2}
    sample = next(r for r in out["A"] + out["B"] if r["query_id"] == "q1")
    assert sample["windows"] == "[10, 20]" and sample["video_file"] == "video_1.mp4"
    absent_row = next(r for r in out["A"] + out["B"] + out["C"] if r["query_id"] == "a1")
    assert absent_row["kind"] == "absent" and absent_row["windows"] == ""


def test_csv_roundtrip_with_bom_and_excel_semicolons(tmp_path):
    rows = [{f: "" for f in lr.REVIEW_FIELDS} | {"query_id": "q1", "query": "Người, uống"}]
    path = tmp_path / "r.csv"
    lr.write_csv(path, lr.REVIEW_FIELDS, rows)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")  # BOM cho Excel
    assert lr.read_csv(path)[0]["query"] == "Người, uống"
    # Excel tiếng Việt thường lưu bằng dấu chấm phẩy
    semi = tmp_path / "s.csv"
    semi.write_text("query_id;verdict;note\nq1;OK;ghi chú\n", encoding="utf-8-sig")
    assert lr.read_csv(semi) == [{"query_id": "q1", "verdict": "OK", "note": "ghi chú"}]


# ------------------------------------------------------------------------ gộp
def _merge(labels, absent, rows, **kw):
    return lr.merge_reviews(labels, absent, rows, reviewed_at="2026-12-20", **kw)


def test_unanimous_ok_is_kept_and_marked_human_verified():
    result = _merge([_label("q1")], [], [_row("q1", "A", "OK", "T"),
                                         _row("q1", "B", "ok", "T")])
    [label] = result.labels
    assert label["query_types"] == ["temporal_cue"]
    assert label["reviewer"] == "A, B (human review)"
    assert label["reviewed_at"] == "2026-12-20" and label["review_status"] == "verified"
    assert label["annotator"] == "Codex"
    assert "original_query" not in label and label["time_windows"] == [[10, 20]]
    assert not result.conflicts and result.agreement["verdict_kappa"] is None


def test_original_input_is_not_mutated():
    original = _label("q1")
    snapshot = json.dumps(original, sort_keys=True)
    _merge([original], [], [_row("q1", "A", "OK"), _row("q1", "B", "OK")])
    assert json.dumps(original, sort_keys=True) == snapshot


def test_agreed_fix_is_applied_and_original_kept():
    fix = dict(types="K", fixed_query="Người phụ nữ cầm cốc bên trái",
               fixed_windows="[12, 18]")
    result = _merge([_label("q1")], [], [_row("q1", "A", "SUA", **fix),
                                         _row("q1", "B", "SUA", **fix)])
    [label] = result.labels
    assert label["query"] == "Người phụ nữ cầm cốc bên trái"
    assert label["time_windows"] == [[12, 18]]
    assert label["original_query"] == "Người phụ nữ cầm cốc"
    assert label["original_time_windows"] == [[10, 20]]


def test_disagreement_becomes_conflict_not_silently_accepted():
    result = _merge([_label("q1")], [], [_row("q1", "A", "OK", "T"),
                                         _row("q1", "B", "OK", "K")])
    assert not result.labels and len(result.conflicts) == 1
    assert "A: OK" in result.conflicts[0]["reviews"]


def test_both_sai_is_rejected_but_split_vote_is_conflict():
    both = _merge([_label("q1")], [], [_row("q1", "A", "SAI"), _row("q1", "B", "SAI")])
    assert both.rejected == ["q1"] and not both.labels and not both.conflicts
    split = _merge([_label("q1")], [], [_row("q1", "A", "SAI"), _row("q1", "B", "OK")])
    assert len(split.conflicts) == 1


def test_missing_second_review_is_incomplete_and_excluded():
    result = _merge([_label("q1")], [], [_row("q1", "A", "OK"),
                                         _row("q1", "B", "")])
    assert "q1" in result.incomplete and not result.labels


def test_same_reviewer_twice_does_not_count_as_two_reviews():
    result = _merge([_label("q1")], [], [_row("q1", "A", "OK"), _row("q1", "A", "OK")])
    assert "q1" in result.incomplete and not result.labels


def test_resolution_settles_conflict():
    rows = [_row("q1", "A", "OK", "T"), _row("q1", "B", "OK", "K")]
    resolution = {"query_id": "q1", "final_verdict": "OK", "final_types": "T;K",
                  "final_query": "", "final_windows": ""}
    result = _merge([_label("q1")], [], rows, resolutions=[resolution])
    assert not result.conflicts
    assert result.labels[0]["query_types"] == ["temporal_cue", "spatial_relation"]


def test_absent_rows_go_to_absent_output_and_keep_empty_windows():
    result = _merge([], [_absent("a1")], [_row("a1", "A", "OK"), _row("a1", "B", "OK")])
    assert not result.labels and result.absent[0]["time_windows"] == []
    assert result.absent[0]["expected_presence"] == "absent"


@pytest.mark.parametrize("row,message", [
    (_row("q1", "A", "MAYBE"), "verdict"),
    (_row("q1", "A", "OK", types=""), "query_types"),
    (_row("q1", "A", "SUA", types="T"), "SUA"),
    (_row("q1", "A", "SUA", types="T", fixed_windows="26-29"), "định dạng"),
])
def test_invalid_review_rows_raise_clear_errors(row, message):
    with pytest.raises(lr.ReviewError, match=message):
        _merge([_label("q1")], [], [row, _row("q1", "B", "OK")])


def test_unknown_query_id_is_an_error():
    with pytest.raises(lr.ReviewError, match="không tồn tại"):
        _merge([_label("q1")], [], [_row("zzz", "A", "OK")])


def test_cohen_kappa_known_values():
    assert lr.cohen_kappa([("a", "a"), ("b", "b"), ("a", "a"), ("b", "b")]) == 1.0
    assert lr.cohen_kappa([("a", "b"), ("b", "a"), ("a", "b"), ("b", "a")]) == -1.0
    assert lr.cohen_kappa([("a", "a")] * 3) is None  # không xác định, không chia cho 0
    assert lr.cohen_kappa([]) is None
    # 2 người, 10 mẫu: đồng ý 8/10, mỗi người chọn 'a' 5/10 -> kappa = 0.6
    pairs = [("a", "a")] * 4 + [("b", "b")] * 4 + [("a", "b"), ("b", "a")]
    assert lr.cohen_kappa(pairs) == pytest.approx(0.6)


def test_agreement_stats_reflect_disagreement():
    labels = [_label(f"q{i}") for i in range(4)]
    rows = []
    for i, (va, vb) in enumerate([("OK", "OK"), ("OK", "OK"), ("SAI", "SAI"), ("OK", "SAI")]):
        rows += [_row(f"q{i}", "A", va, "T"), _row(f"q{i}", "B", vb, "T")]
    stats = _merge(labels, [], rows).agreement
    assert stats["n_pairs"] == 4 and stats["verdict_percent_agreement"] == 0.75
    assert stats["verdict_kappa"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- CLI
def test_cli_export_then_merge_end_to_end(tmp_path):
    manifest = {"videos": [{"video_id": f"video_{i}", "path": f"v/video_{i}.mp4",
                            "duration_s": 50.0, "split": "dev"} for i in (1, 2)]}
    labels = [_label("q1", "video_1"), _label("q2", "video_2")]
    paths = {}
    for name, data in (("manifest", manifest), ("labels", labels), ("absent", [])):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    review_dir = tmp_path / "review"
    assert lr.main(["export", "--manifest", str(paths["manifest"]),
                    "--labels", str(paths["labels"]), "--absent", str(paths["absent"]),
                    "--reviewers", "An,Binh,Chi", "--out-dir", str(review_dir)]) == 0
    for csv_path in review_dir.glob("review_*.csv"):
        rows = lr.read_csv(csv_path)
        for row in rows:
            row["verdict"], row["query_types"] = "OK", "0"
        lr.write_csv(csv_path, lr.REVIEW_FIELDS, rows)
    out_labels, out_absent = tmp_path / "l.json", tmp_path / "a.json"
    assert lr.main(["merge", "--labels", str(paths["labels"]),
                    "--absent", str(paths["absent"]), "--review-dir", str(review_dir),
                    "--reviewed-at", "2026-12-20", "--out-labels", str(out_labels),
                    "--out-absent", str(out_absent)]) == 0
    merged = json.loads(out_labels.read_text(encoding="utf-8"))
    assert [row["query_id"] for row in merged] == ["q1", "q2"]
    assert all(row["review_status"] == "verified" for row in merged)
    assert (review_dir / "agreement.json").exists()
    assert json.loads(paths["labels"].read_text(encoding="utf-8")) == labels  # gốc nguyên vẹn


def test_merge_never_overwrites_filled_conflict_decisions(tmp_path):
    labels, absent = [_label("q1")], []
    paths = {"labels": tmp_path / "l.json", "absent": tmp_path / "a.json"}
    paths["labels"].write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    paths["absent"].write_text("[]", encoding="utf-8")
    review_dir = tmp_path / "review"
    base = {f: "" for f in lr.REVIEW_FIELDS}
    for name, types in (("A", "T"), ("B", "K")):  # bất đồng loại -> xung đột
        lr.write_csv(review_dir / f"review_{name}.csv", lr.REVIEW_FIELDS,
                     [base | {"query_id": "q1", "reviewer": name, "verdict": "OK",
                              "query_types": types}])
    common = ["--labels", str(paths["labels"]), "--absent", str(paths["absent"]),
              "--review-dir", str(review_dir), "--reviewed-at", "2026-12-20",
              "--out-labels", str(tmp_path / "ol.json"),
              "--out-absent", str(tmp_path / "oa.json")]
    assert lr.main(["merge", *common]) == 0
    conflicts = review_dir / "conflicts.csv"
    rows = lr.read_csv(conflicts)
    rows[0].update(final_verdict="OK", final_types="T;K")
    lr.write_csv(conflicts, lr.CONFLICT_FIELDS, rows)
    # chạy lại KHÔNG kèm --resolutions: quyết định đã điền phải được giữ lại
    assert lr.main(["merge", *common]) == 0
    assert any(p.name.startswith("conflicts.da-dien-") for p in review_dir.iterdir())
    kept = next(p for p in review_dir.iterdir() if p.name.startswith("conflicts.da-dien-"))
    assert lr.read_csv(kept)[0]["final_verdict"] == "OK"
    # chạy kèm --resolutions: nhãn được chấp nhận, file quyết định nguyên vẹn
    assert lr.main(["merge", *common, "--resolutions", str(kept)]) == 0
    merged = json.loads((tmp_path / "ol.json").read_text(encoding="utf-8"))
    assert merged[0]["query_types"] == ["temporal_cue", "spatial_relation"]
    assert lr.read_csv(kept)[0]["final_verdict"] == "OK"
    assert lr.read_csv(review_dir / "conflicts_remaining.csv") == []
