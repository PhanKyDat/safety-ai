r"""Đo tốc độ: bao nhiêu camera chạy được ở 5 và 10 khung/giây, với luật ngã cũ (A) và mô hình chuỗi (C).

    .venv\Scripts\python.exe scripts\do_toc_do_nga.py data\videos_test\test_nga_03_dem.mp4 ^
        --extra-model models\ppe_v2_best.pt --extra-model models\fire_v2_best.pt

Đọc sẵn các khung của một video vào bộ nhớ (không đo thời gian đọc luồng), rồi mỗi lượt đưa N khung, mỗi
khung là một camera riêng (bộ bám vết riêng), qua SafetyPipeline.process_batch như module chạy nhiều camera,
và qua luật ngã của từng camera. Luật đồ bảo hộ, cháy và chụp ảnh không đo (giống nhau ở A và C).
Bỏ WARMUP lượt đầu, lấy trung vị và phân vị 95. Chạy được f khung/giây khi phân vị 95 của một lượt <= 1/f.

Đo 12/12/2026, laptop RTX 3050 Ti 4 GB, 3 mô hình (tư thế + PPE v2 + cháy v2), video 720x1280, ~1 người:
  camera  nhận diện p95  luật A  luật C (GRU trên CPU)  chạy được
     1        40 ms      0,0 ms     1,2 ms              10 khung/giây
     4        82 ms      0,0 ms     4,3 ms              10 khung/giây
     8       121 ms      0,1 ms     8,0 ms              5 khung/giây (cả A lẫn C: nghẽn ở nhận diện)
Luật C tốn ~1 ms mỗi camera mỗi khung, không đáng kể so với nhận diện. Giới hạn thật là C cần 10 khung/giây:
máy này gánh tối đa 4 camera với C, 8 camera với A ở 5 khung/giây. Chưa tính Frigate chạy chung GPU.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from safety.fall_seq import FallSeqRule
from safety.pipeline import SafetyPipeline
from safety.rules import FallRule

WARMUP = 10


def p95(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.95 * len(xs)))]


def main() -> int:
    ap = argparse.ArgumentParser(description="Đo số camera chạy được với luật ngã A và C")
    ap.add_argument("video", type=Path)
    ap.add_argument("--model", default="yolo26n-pose.pt")
    ap.add_argument("--extra-model", action="append", default=[])
    ap.add_argument("--mo-hinh-nga", default="models/nga_gru.pt")
    ap.add_argument("--cameras", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--luot", type=int, default=60, help="số lượt đo cho mỗi số camera (sau khởi động)")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / 10))
    khung, i = [], 0
    while len(khung) < WARMUP + args.luot:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            khung.append(img)
        i += 1
    cap.release()
    if len(khung) < WARMUP + args.luot:
        raise SystemExit(f"Video chỉ có {len(khung)} khung ở 10 khung/giây, cần {WARMUP + args.luot}")
    h, w = khung[0].shape[:2]
    print(f"{args.video.name}: {w}x{h}, mô hình {args.model} + {', '.join(args.extra_model) or 'không thêm'}")

    for n in args.cameras:
        cams = [f"cam{j}" for j in range(n)]
        pipeline = SafetyPipeline(model=args.model, camera=cams[0], device=args.device, extra_models=args.extra_model)
        luat = {"A": {c: FallRule(c) for c in cams}, "C": {c: FallSeqRule.tu_tep(c, args.mo_hinh_nga) for c in cams}}
        t_nd, t_luat = [], {"A": [], "C": []}
        for k, img in enumerate(khung):
            ts = k / 10
            t0 = time.perf_counter()
            kq = pipeline.process_batch([(c, ts, img) for c in cams])
            t1 = time.perf_counter()
            moc = {}
            for ban, theo_cam in luat.items():
                s = time.perf_counter()
                for r in kq:
                    theo_cam[r.camera].update(r)
                moc[ban] = time.perf_counter() - s
            if k >= WARMUP:
                t_nd.append(t1 - t0)
                for ban in moc:
                    t_luat[ban].append(moc[ban])
        nguoi = sum(len(r.detections) for r in kq) / n
        print(f"\n{n} camera (khung cuối ~{nguoi:.0f} vật/camera): nhận diện trung vị {statistics.median(t_nd) * 1000:.0f} ms, "
              f"p95 {p95(t_nd) * 1000:.0f} ms mỗi lượt")
        for ban in ("A", "C"):
            luot = [a + b for a, b in zip(t_nd, t_luat[ban])]
            chay = [f for f in (5, 10) if p95(luot) <= 1 / f]
            print(f"  luật {ban}: {statistics.median(t_luat[ban]) * 1000:5.1f} ms/lượt (p95 {p95(t_luat[ban]) * 1000:.1f}), "
                  f"cả lượt p95 {p95(luot) * 1000:.0f} ms -> chạy được: "
                  f"{', '.join(f'{f} khung/giây' for f in chay) or 'dưới 5 khung/giây'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
