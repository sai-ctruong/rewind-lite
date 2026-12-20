"""Test so sánh theo cặp hai lần chạy benchmark (evaluation.compare_runs)."""
import json

import pytest

from evaluation import compare_runs as cr

SHA = {"manifest": "m", "labels": "l", "absent": "a"}


def _report(hits, *, split_of=None, sha=None, miou=None):
    """hits: query_id -> (hit@1, hit@5, r@1_0.5, r@5_0.5, r@5_0.3)."""
    split_of = split_of or {q: "dev" for q in hits}
    keyframe, temporal = [], []
    for q, (h1, h5, t1, t5, t53) in hits.items():
        keyframe.append({"query_id": q, "split": split_of[q], "hit@1": h1, "hit@5": h5})
        temporal.append({"query_id": q, "split": split_of[q], "r@1_tiou_0.5": t1,
                         "r@5_tiou_0.5": t5, "r@5_tiou_0.3": t53,
                         "miou": (miou or {}).get(q, 0.0)})
    return {"input_sha256": sha or SHA, "config": {"split": "all"},
            "keyframe": {"per_query": keyframe}, "temporal": {"per_query": temporal}}


def test_paired_counts_and_mcnemar_are_correct():
    ids = [f"q{i}" for i in range(10)]
    a = _report({q: (1 if i < 3 else 0, 1, 0, 0, 0) for i, q in enumerate(ids)})
    # B đúng hit@1 ở q0..q1 (mất q2) và thêm q5..q9 -> chỉ-B-đúng: 5, chỉ-A-đúng: 1
    b = _report({q: (1 if (i < 2 or i >= 5) else 0, 1, 0, 0, 0) for i, q in enumerate(ids)})
    m = cr.compare_reports(a, b, split="dev")["metrics"]["keyframe_hit@1"]
    assert (m["n"], m["a_correct"], m["b_correct"]) == (10, 3, 7)
    assert (m["b01_only_b_correct"], m["b10_only_a_correct"]) == (5, 1)
    assert m["p_value"] == pytest.approx(0.2188, abs=1e-4)   # 2*P(X<=1), X~Bin(6,.5)
    assert m["significant_at_05"] is False
    assert m["a_ci95"][0] < 0.3 < m["a_ci95"][1]


def test_split_filter_and_miou_difference():
    split_of = {"q1": "dev", "q2": "dev", "q3": "test"}
    a = _report({q: (1, 1, 1, 1, 1) for q in split_of}, split_of=split_of,
                miou={"q1": 0.2, "q2": 0.4, "q3": 0.9})
    b = _report({q: (1, 1, 1, 1, 1) for q in split_of}, split_of=split_of,
                miou={"q1": 0.4, "q2": 0.6, "q3": 0.1})
    dev = cr.compare_reports(a, b, split="dev")
    assert dev["n_queries"] == 2
    assert dev["metrics"]["temporal_miou_top1"]["mean_diff_b_minus_a"] == pytest.approx(0.2)
    test = cr.compare_reports(a, b, split="test")
    assert test["n_queries"] == 1
    assert test["metrics"]["temporal_miou_top1"]["mean_diff_b_minus_a"] == pytest.approx(-0.8)


def test_group_breakdown_supports_multi_label_groups():
    ids = ["q1", "q2", "q3"]
    a = _report({q: (0, 1, 0, 0, 0) for q in ids})
    b = _report({"q1": (1, 1, 0, 0, 0), "q2": (0, 1, 0, 0, 0), "q3": (1, 1, 0, 0, 0)})
    groups = {"q1": ["temporal_cue", "spatial_relation"], "q2": ["temporal_cue"],
              "q3": ["spatial_relation"]}
    result = cr.compare_reports(a, b, split="dev", groups=groups)
    assert result["groups"]["temporal_cue"]["keyframe_hit@1"]["n"] == 2
    assert result["groups"]["spatial_relation"]["keyframe_hit@1"]["b_correct"] == 2
    assert result["groups"]["temporal_cue"]["keyframe_hit@1"]["b_correct"] == 1


def test_exclude_removes_queries_and_records_which_ones():
    split_of = {"q1": "dev", "q2": "dev", "q3": "dev", "q4": "test"}
    a = _report({q: (0, 1, 0, 0, 0) for q in split_of}, split_of=split_of)
    b = _report({"q1": (1, 1, 0, 0, 0), "q2": (1, 1, 0, 0, 0), "q3": (0, 1, 0, 0, 0),
                 "q4": (1, 1, 0, 0, 0)}, split_of=split_of)
    full = cr.compare_reports(a, b, split="dev")
    assert full["n_queries"] == 3 and full["metrics"]["keyframe_hit@1"]["b_correct"] == 2
    assert full["excluded_query_ids"] == []
    part = cr.compare_reports(a, b, split="dev", exclude={"q1", "q4", "khong-co"})
    assert part["n_queries"] == 2 and part["metrics"]["keyframe_hit@1"]["b_correct"] == 1
    assert part["excluded_query_ids"] == ["q1"]   # q4 thuộc split test, id lạ bị bỏ qua
    assert "đã loại 1: q1" in cr.to_markdown(part, "A", "B")


def test_cli_exclude_from_review_summary(tmp_path, capsys):
    a = _report({"q1": (0, 1, 0, 0, 0), "q2": (0, 1, 0, 0, 0), "q3": (0, 1, 0, 0, 0)})
    b = _report({"q1": (1, 1, 0, 0, 0), "q2": (1, 1, 0, 0, 0), "q3": (0, 1, 0, 0, 0)})
    pa, pb, summary = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "s.json"
    pa.write_text(json.dumps(a), encoding="utf-8")
    pb.write_text(json.dumps(b), encoding="utf-8")
    summary.write_text(json.dumps({"needs_recheck": ["q1"], "other": ["q2"]}), encoding="utf-8")
    out = tmp_path / "o.json"
    assert cr.main([str(pa), str(pb), "--exclude-review-flag", "needs_recheck",
                    "--exclude-query-id", "q3", "--review-summary", str(summary),
                    "--output", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["n_queries"] == 1 and result["excluded_query_ids"] == ["q1", "q3"]
    assert cr.main([str(pa), str(pb), "--exclude-review-flag", "khong_ton_tai",
                    "--review-summary", str(summary)]) == 2


def test_incomparable_runs_are_rejected():
    a = _report({"q1": (1, 1, 1, 1, 1)})
    with pytest.raises(cr.IncomparableRunsError, match="labels"):
        cr.compare_reports(a, _report({"q1": (1, 1, 1, 1, 1)},
                                      sha={**SHA, "labels": "other"}))
    with pytest.raises(cr.IncomparableRunsError, match="bộ truy vấn"):
        cr.compare_reports(a, _report({"q1": (1, 1, 1, 1, 1), "q2": (0, 0, 0, 0, 0)}))
    other_split = _report({"q1": (1, 1, 1, 1, 1)})
    other_split["config"]["split"] = "dev"
    with pytest.raises(cr.IncomparableRunsError, match="split"):
        cr.compare_reports(a, other_split)


def test_load_groups_scalar_and_list_fields(tmp_path):
    path = tmp_path / "l.json"
    path.write_text(json.dumps([
        {"query_id": "q1", "category": "action", "query_types": ["temporal_cue"]},
        {"query_id": "q2", "category": "object", "query_types": []},
        {"query_id": "q3", "category": "color"}]), encoding="utf-8")
    assert cr.load_groups(path, "category") == {"q1": ["action"], "q2": ["object"],
                                                "q3": ["color"]}
    types = cr.load_groups(path, "query_types")
    assert types == {"q1": ["temporal_cue"], "q2": ["(không loại nào)"]}


def test_cli_prints_markdown_and_writes_json(tmp_path, capsys):
    a = _report({"q1": (0, 1, 0, 1, 1), "q2": (1, 1, 0, 0, 0)})
    b = _report({"q1": (1, 1, 0, 1, 1), "q2": (1, 1, 0, 0, 0)})
    pa, pb, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "o.json"
    pa.write_text(json.dumps(a), encoding="utf-8")
    pb.write_text(json.dumps(b), encoding="utf-8")
    assert cr.main([str(pa), str(pb), "--split", "dev", "--name-a", "Viet",
                    "--name-b", "Dich", "--output", str(out)]) == 0
    text = capsys.readouterr().out
    assert "A: Viet" in text and "keyframe_hit@1" in text and "chưa phân biệt" in text
    assert json.loads(out.read_text(encoding="utf-8"))["n_queries"] == 2
    assert cr.main([str(pa), str(tmp_path / "missing.json")]) == 2
