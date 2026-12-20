"""Test mốc ngẫu nhiên (evaluation.random_baseline)."""
import json
from pathlib import Path

import numpy as np
import pytest

from evaluation import random_baseline as rb

ROOT = Path(__file__).resolve().parents[1]


def rng(seed=0):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ các hàm nhỏ
def test_best_iou_matches_hand_computed_values_and_takes_the_best_window():
    s, e = np.array([0.0, 10.0, 50.0]), np.array([10.0, 20.0, 60.0])
    iou = rb.best_iou(s, e, [[5.0, 15.0]])                    # [0,10) và [5,15): giao 5, hợp 15
    assert iou == pytest.approx([5 / 15, 5 / 15, 0.0])
    both = rb.best_iou(s, e, [[5.0, 15.0], [50.0, 60.0]])       # nhiều cửa sổ: lấy tốt nhất
    assert both == pytest.approx([5 / 15, 5 / 15, 1.0])


def test_sample_windows_stay_inside_the_video_and_keep_their_length():
    for _ in range(200):
        starts, ends = rb.sample_windows(rng(_), 30.0, [5.0, 12.0, 40.0])   # 40 > 30: bị cắt còn 30
        assert (starts >= 0).all() and (ends <= 30.0 + 1e-9).all()
        assert (ends - starts) == pytest.approx([5.0, 12.0, 30.0])


def test_sample_keyframes_respect_the_gap_and_always_terminate_on_short_videos():
    times = rb.frame_times(120.0)
    picks = rb.sample_keyframes(rng(1), times, 5, 5.0)
    assert len(picks) == 5 and all(abs(a - b) >= 5.0 for i, a in enumerate(picks) for b in picks[:i])
    # video 12 giây: không thể có 5 frame cách nhau 5 giây; phải dừng và vẫn trả đủ 5 nhờ bù frame
    short = rb.sample_keyframes(rng(2), rb.frame_times(12.0), 5, 5.0)
    assert len(short) == 5 and len(set(short)) == 5
    # video chỉ có 2 frame: trả tối đa 2 chứ không treo
    assert len(rb.sample_keyframes(rng(3), np.array([0.0, 0.5]), 5, 5.0)) == 2


def test_frame_grid_follows_the_benchmark_sampling_rule():
    assert len(rb.frame_times(60.0)) == 120                     # 0,5 giây
    assert len(rb.frame_times(1000.0)) == 512                   # trần 512 frame
    assert rb.frame_times(1000.0)[1] == pytest.approx(1000.0 / 512)


def test_poisson_binomial_tail_known_values():
    assert rb.poisson_binomial_tail([0.5, 0.5], 1) == pytest.approx(0.75)
    assert rb.poisson_binomial_tail([0.5, 0.5], 2) == pytest.approx(0.25)
    assert rb.poisson_binomial_tail([0.5, 0.5], 0) == 1.0
    assert rb.poisson_binomial_tail([0.5, 0.5], 3) == 0.0
    assert rb.poisson_binomial_tail([1.0, 1.0, 0.0], 2) == pytest.approx(1.0)
    assert rb.poisson_binomial_tail([0.1] * 10, 10) == pytest.approx(1e-10)


# ------------------------------------------------------------------ mô phỏng
def row(windows):
    return {"time_windows": windows}


def test_hit_at_1_probability_equals_the_fraction_of_frames_inside_the_answer():
    out = rb.simulate_query(rng(0), row([[0.0, 10.0]]), 100.0, lengths=[5.0], n_sim=4000, min_gap_s=5.0)
    assert out["_frac_frames_inside"] == pytest.approx(0.1, abs=0.005)
    assert out["hit@1"] == pytest.approx(0.1, abs=0.03)
    assert out["hit@5"] > out["hit@1"]                            # 5 frame luôn dễ trúng hơn 1


def test_an_answer_covering_the_whole_video_is_always_hit():
    out = rb.simulate_query(rng(0), row([[0.0, 60.0]]), 60.0, lengths=[60.0, 20.0], n_sim=50, min_gap_s=5.0)
    assert out["hit@1"] == out["hit@5"] == out["r@1_tiou_0.5"] == out["r@5_tiou_0.3"] == 1.0
    assert out["miou"] == pytest.approx(1.0)


def test_tiny_answer_with_short_windows_is_almost_never_localised():
    out = rb.simulate_query(rng(0), row([[10.0, 11.0]]), 300.0, lengths=[2.0] * 5, n_sim=500, min_gap_s=5.0)
    assert out["r@1_tiou_0.5"] < 0.02 and out["hit@1"] < 0.02


def test_no_windows_means_no_temporal_probability_but_keyframes_still_simulated():
    out = rb.simulate_query(rng(0), row([[0.0, 50.0]]), 100.0, lengths=[], n_sim=200, min_gap_s=5.0)
    assert out["r@5_tiou_0.5"] == 0.0 and out["hit@5"] > 0.5


def fake_report(n_hit=1):
    kp, tp = [], []
    for i in range(3):
        qid = f"q{i}"
        kp.append({"query_id": qid, "video_id": "v", "split": "dev", "time_windows": [[0.0, 10.0]],
                   "hit@1": int(i < n_hit), "hit@5": 1})
        tp.append({"query_id": qid, "miou": 0.5 if i < n_hit else 0.0, "r@1_tiou_0.3": int(i < n_hit),
                   "r@1_tiou_0.5": int(i < n_hit), "r@5_tiou_0.3": 1, "r@5_tiou_0.5": 0,
                   "predictions": [{"t_start": 0.0, "t_end": 10.0}] * 5})
    kp.append({"query_id": "t0", "video_id": "v", "split": "test", "time_windows": [[0.0, 10.0]], "hit@1": 1, "hit@5": 1})
    return {"keyframe": {"per_query": kp}, "temporal": {"per_query": tp}}


MANIFEST = {"videos": [{"video_id": "v", "duration_s": 100.0}]}


def test_run_reports_system_counts_and_is_deterministic_for_a_seed():
    a = rb.run(fake_report(), MANIFEST, n_sim=200, seed=7)
    b = rb.run(fake_report(), MANIFEST, n_sim=200, seed=7)
    c = rb.run(fake_report(), MANIFEST, n_sim=200, seed=8)
    assert a == b and a != c
    assert a["n_queries"] == 3                                    # truy vấn test không được tính
    assert a["metrics"]["hit@1"]["system"] == 1 and a["metrics"]["hit@5"]["system"] == 3
    # hệ thống đúng 3/3 Hit@5 thì xác suất ngẫu nhiên đạt >=3 phải rất nhỏ nhưng không âm
    assert 0.0 <= a["metrics"]["hit@5"]["p_random_at_least_system"] < 0.5


def test_run_refuses_the_locked_test_split():
    with pytest.raises(ValueError, match="test đã bị khóa"):
        rb.run(fake_report(), MANIFEST, split="test", n_sim=10)


def test_markdown_table_has_every_metric_and_the_caveat():
    table = rb.to_markdown({"vi": rb.run(fake_report(), MANIFEST, n_sim=50)})
    for label in ("Hit@1", "Hit@5", "R@1 tIoU≥0,5", "R@5 tIoU≥0,5", "mIoU top 1"):
        assert label in table
    assert "cùng độ dài" in table


# ------------------------------------------------------------------ gắn với số liệu thật
def test_system_counts_match_the_published_rq1_numbers():
    report = json.loads((ROOT / "docs/benchmark-results/rq1-kaggle-t4-reviewed-dev-vi.json")
                        .read_text(encoding="utf-8"))
    counts = rb.system_counts(report, "dev")
    assert [counts[k] for k in ("hit@1", "hit@5", "r@1_tiou_0.5", "r@5_tiou_0.5", "r@5_tiou_0.3")] == \
        [24, 45, 11, 14, 42]
    assert counts["miou"] == pytest.approx(0.260, abs=0.001)


def test_cli_writes_json_and_markdown_and_rejects_test(tmp_path, capsys):
    report = ROOT / "docs/benchmark-results/rq1-kaggle-t4-reviewed-dev-vi.json"
    out, md = tmp_path / "b.json", tmp_path / "b.md"
    assert rb.main(["--report", str(report), "--name", "vi", "--simulations", "20",
                    "--output", str(out), "--markdown", str(md)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["vi"]["n_queries"] == 60
    assert "| Hit@1 |" in md.read_text(encoding="utf-8")
    assert rb.main(["--report", str(report), "--split", "test", "--simulations", "5"]) == 2
    assert "đã bị khóa" in capsys.readouterr().err
