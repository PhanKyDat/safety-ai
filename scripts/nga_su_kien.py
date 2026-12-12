r"""E1 mức SỰ KIỆN: có báo ngã hay không, so luật ngã đang chạy (bản A) với mô hình chuỗi + heuristics (bản C).

nga_chuoi.py chấm điểm TỪNG KHUNG (AUROC/AUPRC). Hệ thống thật thì phải quyết định báo hay không,
nên ở đây chấm theo sự kiện: P/R/F1, số báo nhầm mỗi giờ, độ trễ từ lúc ngã tới lúc báo.

    .venv\Scripts\python.exe scripts\nga_su_kien.py --train gmdcsa urfall le2i cauca --test nhom
    .venv\Scripts\python.exe scripts\nga_su_kien.py --train gmdcsa urfall le2i --test cauca
    # train bản C (seed 0, cùng cách chia kiểm định) và lưu cho module: python -m safety.cli --nga chuoi
    .venv\Scripts\python.exe scripts\nga_su_kien.py --train gmdcsa urfall le2i cauca --luu models\nga_gru.pt

A  FallRule của safety/rules.py với FallConfig mặc định, phát lại trên khung xương đã trích (không chạy
   lại YOLO). Lưu ý: ngưỡng của A đã được chỉnh tay trên chính video nhóm (17/11), nên trên tập nhom
   phép so nghiêng về phía A.
B  Mô hình GRU của nga_chuoi.py: một người (đã nối mã) có xác suất >= ngưỡng liên tục D giây thì báo.
C  B cộng heuristic "nằm yên" lấy từ nhánh khung bè của A: trong YEN_GIAY gần nhất tâm khung người xê dịch
   không quá FallConfig.wide_max_motion (0,10) lần chiều cao khung. Người ngã thật nằm yên sau cú ngã; người
   đang đi, cúi, cởi áo thì không. Đã thử (11/12): đo xê dịch từ lúc B bắt đầu nghi ngờ thì gộp cả chuyển
   động lúc ngã, sót gần hết; thêm điều kiện "tụt chiều cao" như A thì hỏng ở camera góc cao (người nằm nhìn
   chéo xuống không thấp đi: 16/49 cú ngã CAUCAFall bị chặn), nên bỏ.

Ngưỡng và D của B, C chọn trên tập KIỂM ĐỊNH: để riêng 20% nhóm (người/cảnh) của các bộ train, train mô
hình trên 80% còn lại, chọn cặp (ngưỡng, D) có F1 sự kiện cao nhất trên phần để riêng. Không nhìn tập test.

Sự kiện: video có khung nhãn 1 hoặc 2 là video ngã, mốc ngã là khung đầu tiên như vậy. Báo trong khoảng
[mốc - 1 s, hết video] là đúng (mỗi video tính một lần); báo ở chỗ khác là báo nhầm. Video công khai dừng
1–4 s sau cú ngã, ngắn hơn thời gian luật đòi nằm, nên mọi video (kể cả video không ngã) được giữ khung cuối
thêm --giu-cuoi giây, như evaluate_urfall.py: mô phỏng người ngã nằm yên. Khung giữ là ảnh đứng im tuyệt đối
nên heuristic "nằm yên" của C được lợi trên bộ công khai; video nhóm quay thật 8–10 s sau cú ngã nên công bằng hơn.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from nga_chuoi import chuoi_nguoi, dac_trung, doc_bo, train
from safety.fall_seq import luu
from safety.contracts import BBox, Detection, DetectClass, FrameResult, Keypoint
from safety.rules import FallConfig, FallRule

SOM = 1.0              # báo sớm hơn mốc ngã tối đa chừng này vẫn tính đúng (nhãn đặt mốc lệch vài khung)
NGHI = 60.0            # mỗi người báo xong thì nghỉ, như FallConfig.cooldown
YEN_GIAY = 1.0
NGUONG = np.round(np.arange(0.30, 0.96, 0.05), 2)
THOI_GIAN = (1.0, 2.0, 3.0)


# ---------- dữ liệu ----------

def giu_cuoi(d: dict, giay: float) -> dict:
    """Thêm khung cuối lặp lại `giay` giây (cùng người, cùng mã, cùng nhãn)."""
    if giay <= 0 or len(d["frame"]) < 2:
        return d
    buoc = float(np.median(np.diff(d["ts"])))
    them = int(round(giay / buoc))
    F = len(d["frame"])
    hang = np.where(d["det_i"] == F - 1)[0]
    d = dict(d)
    d["ts"] = np.concatenate([d["ts"], d["ts"][-1] + buoc * np.arange(1, them + 1)]).astype(np.float32)
    d["frame"] = np.concatenate([d["frame"], np.full(them, d["frame"][-1])])
    d["label"] = np.concatenate([d["label"], np.full(them, d["label"][-1])])
    for k in ("track", "box", "conf", "kp"):
        d[k] = np.concatenate([d[k]] + [d[k][hang]] * them)
    d["det_i"] = np.concatenate([d["det_i"]] + [np.full(len(hang), F + j) for j in range(them)])
    return d


def moc_nga(d: dict) -> float | None:
    w = np.where((d["label"] == 1) | (d["label"] == 2))[0]
    return float(d["ts"][w[0]]) if len(w) else None


# ---------- A: luật đang chạy ----------

def cac_khung(d: dict):
    """Khung xương đã trích -> FrameResult từng khung, như SafetyPipeline trả cho luật lúc chạy thật."""
    w, h = (int(x) for x in d["size"])
    for k, ts in enumerate(d["ts"]):
        dets = tuple(
            Detection(DetectClass.PERSON, BBox(*map(float, d["box"][i])), float(d["conf"][i]),
                      None if d["track"][i] < 0 else int(d["track"][i]),
                      tuple(Keypoint(*map(float, p)) for p in d["kp"][i]))
            for i in np.where(d["det_i"] == k)[0])
        yield FrameResult("tai_phat", float(ts), w, h, dets)


def bao_A(d: dict, rule=None) -> list[float]:
    """Báo của một luật chạy từng khung (mặc định FallRule đang chạy; truyền FallSeqRule để kiểm bản trực tuyến)."""
    rule = rule or FallRule("tai_phat", FallConfig())
    return [inc.ts for f in cac_khung(d) for inc in rule.update(f)]


# ---------- B, C: mô hình chuỗi ----------

def xac_suat(d: dict, model, device: str) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Mỗi người: (có mặt (F,), xác suất ngã (F,), khung (F,4))."""
    out = []
    for co, kp, bx in chuoi_nguoi(d).values():
        t = np.where(co)[0]
        p = np.zeros(len(co), np.float32)
        x = torch.tensor(np.stack([dac_trung(co, kp, bx, k) for k in t]), device=device)
        with torch.no_grad():
            p[t] = torch.sigmoid(model(x)).cpu().numpy()
        out.append((co, p, bx))
    return out


def bao_BC(ts: np.ndarray, nguoi, nguong: float, D: float, heuristic: bool) -> list[float]:
    """Người có mặt và xác suất >= ngưỡng liên tục D giây (hở tối đa 1 s như A) thì báo."""
    out = []
    for co, p, bx in nguoi:
        dau, cuoi_thay, nghi_den = None, -1e9, -1e9
        for k in np.where(co)[0]:
            t = ts[k]
            if p[k] < nguong:
                dau = None
                continue
            if dau is None or t - cuoi_thay > 1.0:
                dau = k
            cuoi_thay = t
            if t - ts[dau] < D or t < nghi_den:
                continue
            if heuristic and not nam_yen(ts, co, bx, k):
                continue
            out.append(float(t))
            nghi_den = t + NGHI
    return out


def nam_yen(ts, co, bx, k: int) -> bool:
    """Heuristic của bản C: trong YEN_GIAY gần nhất tâm khung xê dịch không quá wide_max_motion lần chiều cao."""
    doan = [j for j in np.where(co[: k + 1])[0] if ts[k] - ts[j] <= YEN_GIAY]
    b = bx[doan]
    tam = (b[:, :2] + b[:, 2:]) / 2
    return np.ptp(tam[:, 0]) + np.ptp(tam[:, 1]) <= FallConfig().wide_max_motion * (bx[k, 3] - bx[k, 1])


# ---------- chấm ----------

def dem(d: dict, bao: list[float]) -> tuple[int, int, int, float | None]:
    """(đúng, nhầm, sót, độ trễ giây) của một video."""
    moc = moc_nga(d)
    if moc is None:
        return 0, len(bao), 0, None
    trong = [t for t in bao if t >= moc - SOM]
    return int(bool(trong)), len(bao) - len(trong), int(not trong), (min(trong) - moc) if trong else None


def f1(dung: int, nham: int, sot: int) -> float:
    return 2 * dung / (2 * dung + nham + sot) if dung else 0.0


def tong(dong: list[tuple]) -> tuple[int, int, int]:
    return tuple(int(sum(r[i] for r in dong)) for i in range(3))


def chon_nguong(videos, model, device: str, heuristic: bool) -> tuple[float, float]:
    xs = [(d, xac_suat(d, model, device)) for _, d in videos]
    tot = None
    for D in THOI_GIAN:
        for n in NGUONG:
            dung, nham, sot = tong([dem(d, bao_BC(d["ts"], ng, n, D, heuristic)) for d, ng in xs])
            khoa = (f1(dung, nham, sot), -nham)
            if tot is None or khoa > tot[0]:
                tot = (khoa, float(n), D)
    return tot[1], tot[2]


def khoang_hieu(a: list[tuple], c_seed: list[list[tuple]], lan: int = 1000, seed: int = 0):
    """Bootstrap theo video: khoảng 95% của F1 A, F1 C (trung bình qua seed) và hiệu C - A ghép cặp."""
    rng = np.random.default_rng(seed)
    n = len(a)
    fa, fc, hieu = [], [], []
    for _ in range(lan):
        chon = rng.integers(0, n, n)
        x = f1(*tong([a[i] for i in chon]))
        y = np.mean([f1(*tong([c[i] for i in chon])) for c in c_seed])
        fa.append(x)
        fc.append(y)
        hieu.append(y - x)
    return [tuple(np.percentile(v, [2.5, 97.5])) for v in (fa, fc, hieu)]


def in_dong(ten: str, dong: list[tuple], gio: float) -> None:
    dung, nham, sot = tong(dong)
    p = dung / (dung + nham) if dung + nham else 0.0
    r = dung / (dung + sot) if dung + sot else 0.0
    tre = [x[3] for x in dong if x[3] is not None]
    print(f"  {ten:28s} bắt {dung}/{dung + sot}  nhầm {nham:3d} ({nham / gio:5.1f}/giờ)  "
          f"P {p:.2f}  R {r:.2f}  F1 {f1(dung, nham, sot):.2f}  trễ trung vị {np.median(tre) if tre else float('nan'):.1f} s")


def chia_kiem_dinh(videos, seed: int, ti_le: float = 0.2):
    """Để riêng ti_le số NHÓM (bộ + người/cảnh, phần tên trước dấu _) làm tập kiểm định."""
    nhom = sorted({(bo, ten.split("_")[0]) for bo, ten, _ in videos})
    rng = np.random.default_rng(seed)
    rieng = {nhom[i] for i in rng.choice(len(nhom), max(1, round(ti_le * len(nhom))), replace=False)}
    tr = [(ten, d) for bo, ten, d in videos if (bo, ten.split("_")[0]) not in rieng]
    kd = [(ten, d) for bo, ten, d in videos if (bo, ten.split("_")[0]) in rieng]
    return tr, kd


def main() -> int:
    ap = argparse.ArgumentParser(description="E1 mức sự kiện: luật A so với mô hình chuỗi B/C")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", default=[])
    ap.add_argument("--luu", type=Path, default=None,
                    help="train bản C với seed 0, chọn ngưỡng trên tập kiểm định rồi lưu vào tệp này (không chấm test)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--giu-cuoi", type=float, default=4.0, dest="giu_cuoi")
    ap.add_argument("--mo-hinh", choices=["gru", "tcn", "stgcn"], default="gru", dest="mo_hinh",
                    help="kiến trúc bản B/C; --luu chỉ nhận gru (bản module chạy)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if {"nhom", "cctv"} & set(args.train):
        raise SystemExit("Video nhóm và video CCTV là tập TEST, không được dùng để train")

    goc = [(bo, ten, d) for bo in args.train for ten, d in doc_bo(bo)]
    if args.luu:
        # Seed cố định từ trước, không chọn seed theo kết quả test
        tr, kd = chia_kiem_dinh(goc, 0)
        if args.mo_hinh != "gru":
            raise SystemExit("--luu chỉ hỗ trợ gru: safety/fall_seq.py chạy GRU")
        model = train(tr, args.epochs, 0, args.device)
        n, D = chon_nguong([(ten, giu_cuoi(d, args.giu_cuoi)) for ten, d in kd], model, args.device, True)
        luu(args.luu, model.cpu(), n, D, fps=10.0)
        print(f"Đã lưu {args.luu}: ngưỡng {n:.2f}, D {D:.0f} s, train {'+'.join(args.train)}")
        return 0
    if not args.test:
        raise SystemExit("Cần --test hoặc --luu")
    tests = {bo: [(ten, giu_cuoi(d, args.giu_cuoi)) for ten, d in doc_bo(bo)] for bo in args.test}
    a_cua = {bo: [dem(d, bao_A(d)) for _, d in v] for bo, v in tests.items()}
    kq = {bo: {"B": [], "C": []} for bo in tests}
    for seed in range(args.seeds):
        tr, kd = chia_kiem_dinh(goc, seed)
        kd = [(ten, giu_cuoi(d, args.giu_cuoi)) for ten, d in kd]
        model = train(tr, args.epochs, seed, args.device, kieu=args.mo_hinh)
        for ban, heur in (("B", False), ("C", True)):
            n, D = chon_nguong(kd, model, args.device, heur)
            print(f"  seed {seed} bản {ban}: ngưỡng {n:.2f}, D {D:.0f} s (chọn trên {len(kd)} video kiểm định)")
            for bo, v in tests.items():
                kq[bo][ban].append([dem(d, bao_BC(d["ts"], xac_suat(d, model, args.device), n, D, heur)) for _, d in v])

    for bo, v in tests.items():
        gio = sum(float(d["ts"][-1]) for _, d in v) / 3600
        so_nga = sum(moc_nga(d) is not None for _, d in v)
        print(f"\nTest {bo} (train {'+'.join(args.train)}, {args.mo_hinh}): {len(v)} video, {so_nga} cú ngã, "
              f"{gio * 60:.0f} phút (đã giữ khung cuối {args.giu_cuoi:g} s), {args.seeds} seed")
        in_dong("A luật đang chạy", a_cua[bo], gio)
        for ban in ("B", "C"):
            for s, dong in enumerate(kq[bo][ban]):
                in_dong(f"{ban} seed {s}", dong, gio)
            ka, kc, kh = khoang_hieu(a_cua[bo], kq[bo][ban])
            f_tb = np.mean([f1(*tong(d)) for d in kq[bo][ban]])
            print(f"  -> F1 A {f1(*tong(a_cua[bo])):.2f} [{ka[0]:.2f}–{ka[1]:.2f}]   "
                  f"F1 {ban} trung bình {f_tb:.2f} [{kc[0]:.2f}–{kc[1]:.2f}]   "
                  f"hiệu {ban} − A [{kh[0]:+.2f} – {kh[1]:+.2f}] (không chứa 0 = có ý nghĩa)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
