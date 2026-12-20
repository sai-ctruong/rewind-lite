"""Gắn loại truy vấn (RQ2): bản nháp AI -> CSV cho người sửa -> file loại truy vấn.

Loại truy vấn là nhãn song song, một câu có thể thuộc nhiều loại hoặc không loại nào:

    T  temporal_cue      có từ/ngữ chỉ thứ tự hoặc vị trí thời gian: "rồi", "sau khi",
                         "trước khi", "lần nữa", "trong lúc", "khi", "vừa...vừa", "ở giữa đoạn".
                         Hai hành động nối bằng "và" KHÔNG tính nếu không có từ chỉ thời gian.
    K  spatial_relation  nêu vị trí tương đối của một thực thể so với thực thể khác: "cạnh",
                         "bên phải/trái", "trước mặt", "phía trên", "gần", "đặt trên <vật>".
                         "trên bàn", "tại bàn" chỉ là bối cảnh nên KHÔNG tính. "quay sang phải"
                         là hướng cơ thể, không phải quan hệ giữa hai thực thể nên KHÔNG tính.
    N  multi_entity      có từ hai thực thể trở lên (người hoặc vật) đóng vai các bên của một
                         quan hệ: vị trí, trao nhận, rót vào, đến gần, hoặc liệt kê song song.
                         Đối tượng trực tiếp của một hành động đơn ("uống từ cốc"), dụng cụ
                         ("dùng thìa") và mốc nền (bàn, mép bàn) KHÔNG tính.

Các định nghĩa này là QUY ƯỚC của đề tài (có chỗ mơ hồ nên bản nháp có cột ai_confidence).
Bản nháp do AI soạn chỉ dựa vào chữ của câu truy vấn, trước khi xem kết quả tìm kiếm.
Nếu người review điền cột human_types thì giá trị đó thay bản nháp và được ghi source=human.

    python -m evaluation.query_types export   # nháp AI -> query_types_review.csv
    python -m evaluation.query_types build    # CSV đã điền -> corpus_v3_query_types.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Mapping, Sequence

from evaluation.label_review import (QUERY_TYPES, ReviewError, ensure_utf8_output,
                                     format_types, parse_types, read_csv, write_csv)

SCHEMA_VERSION = 1
DEFINITIONS = {
    "temporal_cue": "có từ/ngữ chỉ thứ tự hoặc vị trí thời gian (rồi, sau khi, trước khi, "
                    "lần nữa, trong lúc, khi, vừa...vừa, ở giữa đoạn); 'và' nối hai hành động "
                    "không tính",
    "spatial_relation": "vị trí tương đối giữa hai thực thể (cạnh, bên phải/trái, trước mặt, "
                        "phía trên, gần, đặt trên vật khác); 'trên bàn' và hướng cơ thể không tính",
    "multi_entity": "từ hai thực thể (người hoặc vật) là các bên của một quan hệ (vị trí, trao "
                    "nhận, rót vào, đến gần) hoặc được liệt kê song song; đối tượng của hành "
                    "động đơn, dụng cụ và mốc nền không tính",
}
DRAFT_FIELDS = ["query_id", "ai_types", "ai_confidence", "ai_note"]
REVIEW_FIELDS = ["query_id", "split", "video_id", "query", "ai_types", "ai_confidence",
                 "ai_note", "human_types", "human_note"]
CONFIDENCE = ("chac", "mo_ho")


def build_review_rows(labels: Sequence[Mapping], draft_rows: Sequence[Mapping]) -> list[dict]:
    draft = {r["query_id"]: r for r in draft_rows}
    ids = {row["query_id"] for row in labels}
    missing, extra = sorted(ids - draft.keys()), sorted(draft.keys() - ids)
    if missing or extra:
        raise ReviewError(f"bản nháp loại truy vấn không khớp nhãn; thiếu {missing}, thừa {extra}")
    rows = []
    for label in sorted(labels, key=lambda r: (r["split"], r["query_id"])):
        d = draft[label["query_id"]]
        if parse_types(d.get("ai_types", ""), query_id=label["query_id"]) is None:
            raise ReviewError(f"{label['query_id']}: bản nháp chưa có ai_types")
        if d.get("ai_confidence") not in CONFIDENCE:
            raise ReviewError(f"{label['query_id']}: ai_confidence phải là {'/'.join(CONFIDENCE)}")
        rows.append({"query_id": label["query_id"], "split": label["split"],
                     "video_id": label["video_id"], "query": label["query"],
                     "ai_types": d["ai_types"], "ai_confidence": d["ai_confidence"],
                     "ai_note": d.get("ai_note", ""), "human_types": "", "human_note": ""})
    return rows


def build_types_file(review_rows: Sequence[Mapping], *, reviewer: str | None = None,
                     reviewed_at: str | None = None) -> dict:
    types: dict[str, dict] = {}
    for row in review_rows:
        qid = row["query_id"]
        ai = parse_types(row.get("ai_types", ""), query_id=qid)
        if ai is None:
            raise ReviewError(f"{qid}: thiếu ai_types")
        human = parse_types(row.get("human_types", ""), query_id=qid)
        final = ai if human is None else human
        types[qid] = {"split": row["split"], "types": [t for t in QUERY_TYPES if t in final],
                      "source": "ai_draft" if human is None else "human",
                      "ai_types": [t for t in QUERY_TYPES if t in ai],
                      "ai_confidence": row.get("ai_confidence", "")}
        if (row.get("human_note") or "").strip():
            types[qid]["human_note"] = row["human_note"].strip()   # vd. lý do sửa sau khi rà soát
    n_human = sum(v["source"] == "human" for v in types.values())
    if n_human and not reviewer:
        raise ReviewError("có loại do người điền nhưng chưa nêu tên người review (--reviewer)")
    status = ("ai_draft_unverified" if n_human == 0 else
              "human_verified" if n_human == len(types) else "partially_human_verified")
    return {"schema_version": SCHEMA_VERSION, "definitions": DEFINITIONS, "status": status,
            "reviewer": reviewer if n_human else None,
            "reviewed_at": (reviewed_at or date.today().isoformat()) if n_human else None,
            "n_queries": len(types), "n_human": n_human, "n_ai_draft": len(types) - n_human,
            "n_changed_by_human": sum(v["source"] == "human" and v["types"] != v["ai_types"]
                                      for v in types.values()),
            "types": types}


def load_type_groups(path: Path) -> dict[str, list[str]]:
    """query_id -> danh sách loại (rỗng thành '(không loại nào)'), cho compare_runs."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {qid: (list(v["types"]) or ["(không loại nào)"]) for qid, v in data["types"].items()}


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_export(args) -> int:
    rows = build_review_rows(_load(args.labels), read_csv(args.draft))
    if args.out.exists() and any(r.get("human_types") for r in read_csv(args.out)):
        print(f"LỖI: {args.out} đã có loại do người điền; không ghi đè. Đổi --out hoặc xóa file.",
              file=sys.stderr)
        return 2
    write_csv(args.out, REVIEW_FIELDS, rows, delimiter=args.delimiter)
    print(f"{args.out}: {len(rows)} dòng, {sum(r['ai_confidence'] == 'mo_ho' for r in rows)} dòng "
          "đánh dấu mơ hồ")
    return 0


def cmd_build(args) -> int:
    data = build_types_file(read_csv(args.review), reviewer=args.reviewer,
                            reviewed_at=args.reviewed_at)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{args.out}: trạng thái {data['status']}; {data['n_human']} do người điền "
          f"({data['n_changed_by_human']} khác nháp), {data['n_ai_draft']} là nháp AI")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ensure_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="ghép nháp AI với nhãn thành CSV cho người sửa")
    exp.add_argument("--labels", type=Path,
                     default=Path("data/annotations/corpus_v3_labels_single_review.json"))
    exp.add_argument("--draft", type=Path,
                     default=Path("data/annotations/reviews/query_types_ai_draft.csv"))
    exp.add_argument("--out", type=Path,
                     default=Path("data/annotations/reviews/query_types_review.csv"))
    exp.add_argument("--delimiter", choices=(";", ","), default=";",
                     help="dấu tách cột; ';' để bấm đúp mở bằng Excel tiếng Việt, ',' cho "
                          "Google Sheets/Excel tiếng Anh (đọc lại thì cả hai đều được)")
    exp.set_defaults(func=cmd_export)
    bld = sub.add_parser("build", help="CSV đã điền -> file loại truy vấn")
    bld.add_argument("--review", type=Path,
                     default=Path("data/annotations/reviews/query_types_review.csv"))
    bld.add_argument("--out", type=Path,
                     default=Path("data/annotations/corpus_v3_query_types.json"))
    bld.add_argument("--reviewer", help="tên người đã thật sự điền cột human_types")
    bld.add_argument("--reviewed-at")
    bld.set_defaults(func=cmd_build)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
