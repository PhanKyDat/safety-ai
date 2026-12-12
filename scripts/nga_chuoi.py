r"""E1: mô hình ngã theo CHUỖI khung xương (bản B trong docs/ke-hoach-paper.md), so với điểm nghiêng
từng khung của luật hiện tại (bản A).

Đọc tệp .npz do scripts/trich_khung_xuong.py ghi ở data/khung_xuong/<bo>/, không chạy lại YOLO.

    # train trên GMDCSA24, chấm trên UR Fall và video nhóm
    .venv\Scripts\python.exe scripts\nga_chuoi.py --train gmdcsa --test urfall nhom
    # chia theo người trên GMDCSA24 (mỗi lần để riêng 1 người làm test)
    .venv\Scripts\python.exe scripts\nga_chuoi.py --loso gmdcsa

Mục tiêu từng khung: người đã ngã và đang nằm dưới sàn (nhãn 2) = 1; bình thường (0) và nằm chủ động
(3) = 0; đang ngã (1) và không nhãn (-1) bỏ ra, như tác giả UR Fall làm.

Điểm một khung của video = điểm cao nhất trong số người có mặt ở khung đó; khung không thấy ai = 0
(cả A lẫn B), nên hai bản chấm trên cùng tập khung. Báo AUROC, AUPRC kèm mức ngẫu nhiên, cho mọi khung
và cho riêng khung thấy người (tách lỗi "YOLO không thấy người" khỏi lỗi của mô hình chuỗi).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch import nn

from safety.evaluation import auroc, average_precision
from safety.fall_seq import SO_DAC_TRUNG, GRUNga, dac_trung  # noqa: F401  (dac_trung dùng lại ở nga_su_kien.py)

GOC = Path("data/khung_xuong")
NOI_MA_GIAY = 1.0          # mã mới xuất hiện trong 1 s sau khi mã cũ mất, gần chỗ cũ -> cùng người


# ---------- đọc và nối mã ----------

def doc_bo(bo: str) -> list[tuple[str, dict]]:
    tep = sorted((GOC / bo).glob("*.npz"))
    if not tep:
        raise SystemExit(f"Chưa có {GOC / bo}: chạy scripts/trich_khung_xuong.py trước")
    return [(f.stem, dict(np.load(f))) for f in tep]


def noi_ma(d: dict) -> np.ndarray:
    """Mã bám vết -> mã người. ByteTrack hay cấp mã mới đúng lúc người chạm sàn (docs/luat-nga.md),
    nên mã bắt đầu trong NOI_MA_GIAY sau khi một mã khác kết thúc, tâm khung cách không quá nửa
    chiều cao, thì coi là cùng người."""
    track, det_i, box, ts = d["track"], d["det_i"], d["box"], d["ts"]
    nguoi = np.full(len(track), -1, np.int32)
    ma_list = sorted((m for m in set(track.tolist()) if m >= 0), key=lambda m: det_i[track == m].min())
    het: dict[int, tuple[int, float, np.ndarray]] = {}   # người -> (khung cuối, giây cuối, hộp cuối)
    for m in ma_list:
        hang = np.where(track == m)[0]                      # theo thứ tự khung
        k0, b0 = det_i[hang[0]], box[hang[0]]
        chon = None
        for p, (k_het, t_het, b_het) in het.items():
            if k_het >= k0:                                 # người p vẫn đang có mặt: không phải nối tiếp
                continue
            cao = max(b_het[3] - b_het[1], b0[3] - b0[1])
            kc = np.hypot(*((b_het[:2] + b_het[2:]) / 2 - (b0[:2] + b0[2:]) / 2))
            if ts[k0] - t_het <= NOI_MA_GIAY and kc <= 0.5 * cao:
                chon = p
                break
        p = len(het) if chon is None else chon
        nguoi[hang] = p
        k_cuoi = det_i[hang[-1]]
        het[p] = (k_cuoi, float(ts[k_cuoi]), box[hang[-1]])
    return nguoi


# ---------- đặc trưng ----------

def chuoi_nguoi(d: dict) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Người -> (có mặt (F,), điểm khớp (F,17,3), khung (F,4)) trên trục khung của video."""
    F = len(d["frame"])
    nguoi = noi_ma(d)
    out = {}
    for p in set(nguoi.tolist()) - {-1}:
        co = np.zeros(F, bool)
        kp = np.zeros((F, 17, 3), np.float32)
        bx = np.zeros((F, 4), np.float32)
        for h in np.where(nguoi == p)[0]:
            k = d["det_i"][h]
            co[k], kp[k], bx[k] = True, d["kp"][h], d["box"][h]
        out[p] = (co, kp, bx)
    return out


def muc_tieu(nhan: int) -> int | None:
    return {2: 1, 0: 0, 3: 0}.get(int(nhan))


def doi_goc_nhin(kp: np.ndarray, bx: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Giả lập camera đặt cao hơn: nén trục dọc (người bị co ngắn khi nhìn chéo xuống) và xoay nhẹ.
    Cả chuỗi của một người dùng chung một phép biến đổi. Bộ train (UR Fall, GMDCSA24) quay ngang
    người, còn camera nhà xưởng treo cao: đây là cách rẻ nhất để thu hẹp khoảng cách đó."""
    sy, goc = rng.uniform(0.4, 1.0), np.radians(rng.uniform(-15, 15))
    M = np.array([[np.cos(goc), -np.sin(goc)], [np.sin(goc), np.cos(goc)]]) @ np.diag([1.0, sy])
    kp2 = kp.copy()
    kp2[..., :2] = kp[..., :2] @ M.T
    goc4 = np.stack([bx[:, [0, 1]], bx[:, [2, 1]], bx[:, [0, 3]], bx[:, [2, 3]]], 1) @ M.T   # (F,4,2)
    bx2 = np.concatenate([goc4.min(1), goc4.max(1)], 1).astype(np.float32)
    return kp2, bx2


def mau_train(videos, lat: bool, goc_nhin: int = 0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """goc_nhin: số bản giả lập camera cao thêm cho mỗi người (0 = tắt)."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _, d in videos:
        for co, kp0, bx0 in chuoi_nguoi(d).values():
          for kp, bx in [(kp0, bx0)] + [doi_goc_nhin(kp0, bx0, rng) for _ in range(goc_nhin)]:
            for t in np.where(co)[0]:
                y = muc_tieu(d["label"][t])
                if y is None:
                    continue
                for l in ([False, True] if lat else [False]):
                    xs.append(dac_trung(co, kp, bx, t, l))
                    ys.append(y)
    return np.stack(xs), np.array(ys, np.float32)


# ---------- mô hình ----------

class TCNNga(nn.Module):
    """Tích chập 1 chiều theo thời gian, 3 lớp giãn cách 1, 2, 4 (vùng nhìn 15 khung), gộp max theo thời gian."""

    def __init__(self, an: int = 64):
        super().__init__()
        lop, vao = [], SO_DAC_TRUNG
        for gian in (1, 2, 4):
            lop += [nn.Conv1d(vao, an, 3, padding=gian, dilation=gian), nn.BatchNorm1d(an), nn.ReLU()]
            vao = an
        self.tcn = nn.Sequential(*lop)
        self.ra = nn.Linear(an, 1)

    def forward(self, x):                       # x (B, T, 56)
        return self.ra(self.tcn(x.transpose(1, 2)).amax(-1)).squeeze(-1)


# Cạnh khung xương COCO (chỉ số từ 0), như danh sách skeleton của bộ COCO
CANH_COCO = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
             (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


def ke_chuan_hoa() -> torch.Tensor:
    """Ma trận kề 17x17 có tự nối, chuẩn hoá D^-1/2 (A+I) D^-1/2 (một phân hoạch, như GCN)."""
    A = torch.eye(17)
    for i, j in CANH_COCO:
        A[i, j] = A[j, i] = 1.0
    d = A.sum(1).rsqrt()
    return d[:, None] * A * d[None, :]


class KhoiSTGCN(nn.Module):
    def __init__(self, vao: int, ra: int, k_t: int = 5):
        super().__init__()
        self.gcn = nn.Conv2d(vao, ra, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(ra), nn.ReLU(), nn.Conv2d(ra, ra, (k_t, 1), padding=(k_t // 2, 0)),
                                 nn.BatchNorm2d(ra))
        self.tat = nn.Identity() if vao == ra else nn.Sequential(nn.Conv2d(vao, ra, 1), nn.BatchNorm2d(ra))

    def forward(self, x, A):                    # x (B, C, T, V)
        y = torch.einsum("bctv,vw->bctw", self.gcn(x), A)
        return torch.relu(self.tcn(y) + self.tat(x))


class STGCNNga(nn.Module):
    """ST-GCN nhẹ: mỗi khớp mang x, y, độ tin cậy và 5 giá trị khung người; 3 khối 32-64-64 kênh,
    nhân thời gian 5 khung (0,5 s ở 10 khung/giây), gộp trung bình theo thời gian và khớp."""

    def __init__(self):
        super().__init__()
        self.register_buffer("A", ke_chuan_hoa())
        self.bn = nn.BatchNorm1d(8 * 17)
        self.khoi = nn.ModuleList([KhoiSTGCN(8, 32), KhoiSTGCN(32, 64), KhoiSTGCN(64, 64)])
        self.ra = nn.Linear(64, 1)

    def forward(self, x):                       # x (B, T, 56) -> (B, 8, T, 17)
        B, T_, _ = x.shape
        xy = x[..., :34].reshape(B, T_, 17, 2)
        conf = x[..., 34:51].unsqueeze(-1)
        hop = x[..., 51:56].unsqueeze(2).expand(B, T_, 17, 5)
        z = torch.cat([xy, conf, hop], -1)                                   # (B, T, 17, 8)
        z = self.bn(z.permute(0, 2, 3, 1).reshape(B, 17 * 8, T_)).reshape(B, 17, 8, T_).permute(0, 2, 3, 1)
        for k in self.khoi:
            z = k(z, self.A)
        return self.ra(z.mean((2, 3))).squeeze(-1)


MO_HINH = {"gru": GRUNga, "tcn": TCNNga, "stgcn": STGCNNga}


def train(videos, epochs: int, seed: int, device: str, goc_nhin: int = 0, kieu: str = "gru") -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x, y = mau_train(videos, lat=True, goc_nhin=goc_nhin, seed=seed)
    duong = max(float(y.sum()), 1.0)
    model = MO_HINH[kieu]().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - duong) / duong, device=device))
    xt, yt = torch.tensor(x, device=device), torch.tensor(y, device=device)
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(yt), device=device).split(256):
            opt.zero_grad()
            loss_fn(model(xt[b]), yt[b]).backward()
            opt.step()
    model.eval()
    if seed == 0:
        so_tham_so = sum(t.numel() for t in model.parameters())
        print(f"  train {kieu} ({so_tham_so} tham số): {len(y)} cửa sổ (đã lật trái/phải), {int(y.sum())} dương")
    return model


# ---------- chấm ----------

def diem_nghieng(kp: np.ndarray) -> float | None:
    """Điểm của bản A, y như evaluate_urfall.py: min(góc thân, góc chân)/90, thiếu chân thì góc thân."""
    def giua(a, b):
        if kp[a, 2] < 0.3 or kp[b, 2] < 0.3:
            return None
        return (kp[a, :2] + kp[b, :2]) / 2

    def nghieng(tren, duoi):
        return np.degrees(np.arctan2(abs(tren[0] - duoi[0]), abs(duoi[1] - tren[1])))

    vai, hong = giua(5, 6), giua(11, 12)
    if vai is None or hong is None:
        return None
    chan = giua(15, 16)
    if chan is None:
        chan = giua(13, 14)
    than = nghieng(vai, hong)
    return (min(than, nghieng(hong, chan)) if chan is not None else than) / 90.0


def cham(videos, model: GRUNga, device: str):
    """Trả về (nhãn, điểm A, điểm B, thấy người, video) cho mọi khung có nhãn dùng được."""
    out = []
    for ten, d in videos:
        F = len(d["frame"])
        a = np.zeros(F)
        b = np.zeros(F)
        thay = np.zeros(F, bool)
        for h in range(len(d["det_i"])):
            s = diem_nghieng(d["kp"][h])
            k = d["det_i"][h]
            thay[k] = True
            if s is not None:
                a[k] = max(a[k], s)
        for co, kp, bx in chuoi_nguoi(d).values():
            ts_ = np.where(co)[0]
            if len(ts_) == 0:
                continue
            x = torch.tensor(np.stack([dac_trung(co, kp, bx, t) for t in ts_]), device=device)
            with torch.no_grad():
                p = torch.sigmoid(model(x)).cpu().numpy()
            b[ts_] = np.maximum(b[ts_], p)
        for t in range(F):
            y = muc_tieu(d["label"][t])
            if y is not None:
                out.append((y, a[t], b[t], thay[t], ten))
    return out


def chi_so(kq, i: int) -> tuple[float, float]:
    y = [r[0] for r in kq]
    s = [r[i] for r in kq]
    return auroc(y, s), average_precision(y, s)


def khoang_tin_cay(cac_kq: list[list], i: int, lan: int = 1000, seed: int = 0,
                   tru_a: bool = False) -> tuple[tuple[float, float], tuple[float, float]]:
    """Khoảng tin cậy 95% bootstrap, lấy mẫu lại THEO VIDEO (khung trong một video không độc lập).
    cac_kq: kết quả từng seed; mỗi lần lấy mẫu dùng chung một bộ video cho mọi seed rồi lấy trung bình,
    để khoảng bao đúng con số trung bình qua seed được báo cáo.
    tru_a: khoảng của hiệu (cột i) - A trên CÙNG mẫu (bootstrap ghép cặp); không chứa 0 thì hơn kém có ý nghĩa."""
    rng = np.random.default_rng(seed)
    theo_video = []
    for kq in cac_kq:
        d: dict[str, list] = {}
        for r in kq:
            d.setdefault(r[4], []).append(r)
        theo_video.append(d)
    ten = list(theo_video[0])
    a, p = [], []
    for _ in range(lan):
        chon = rng.choice(ten, len(ten))
        mau = [[r for v in chon for r in d[v]] for d in theo_video]
        y = [r[0] for r in mau[0]]
        if 0 < sum(y) < len(y):
            so = np.mean([chi_so(m, i) for m in mau], axis=0)
            if tru_a:
                so = so - np.array(chi_so(mau[0], 1))
            a.append(so[0])
            p.append(so[1])
    return tuple(np.percentile(a, [2.5, 97.5])), tuple(np.percentile(p, [2.5, 97.5]))


def bao_cao(ten: str, cac_lan: list[list], kieu: str = "gru") -> None:
    """cac_lan: kết quả chấm của từng seed (A giống nhau mọi seed vì là luật, không train)."""
    kq0 = cac_lan[0]
    y = [r[0] for r in kq0]
    print(f"\n{ten}: {len(y)} khung, {sum(y)} khung đã ngã, {len({r[4] for r in kq0})} video, {len(cac_lan)} seed")
    for nhom, loc in (("mọi khung", lambda r: True), ("khung thấy người", lambda r: r[3])):
        lan = [[r for r in kq if loc(r)] for kq in cac_lan]
        yy = [r[0] for r in lan[0]]
        if not yy or sum(yy) in (0, len(yy)):
            continue
        for ban, i in (("A luật nghiêng", 1), (f"B chuỗi {kieu.upper()}", 2)):
            dung = lan[:1] if i == 1 else lan
            so = np.array([chi_so(k, i) for k in dung])
            (a_lo, a_hi), (p_lo, p_hi) = khoang_tin_cay(dung, i)
            sd = f" ±{so[:, 0].std():.3f}/±{so[:, 1].std():.3f} qua seed" if len(so) > 1 else ""
            print(f"  {nhom:16s} {ban:15s} AUROC {so[:, 0].mean():.3f} [{a_lo:.2f}–{a_hi:.2f}]  "
                  f"AUPRC {so[:, 1].mean():.3f} [{p_lo:.2f}–{p_hi:.2f}]{sd}  (ngẫu nhiên {sum(yy) / len(yy):.3f})")
        (a_lo, a_hi), (p_lo, p_hi) = khoang_tin_cay(lan, 2, tru_a=True)
        print(f"  {nhom:16s} {'hiệu B − A':15s} AUROC [{a_lo:+.2f} – {a_hi:+.2f}]  AUPRC [{p_lo:+.2f} – {p_hi:+.2f}]"
              f"  (ghép cặp; không chứa 0 = khác biệt có ý nghĩa)")


def main() -> int:
    ap = argparse.ArgumentParser(description="E1: mô hình ngã theo chuỗi khung xương")
    ap.add_argument("--train", nargs="*", default=[], help="bộ để train, vd gmdcsa urfall")
    ap.add_argument("--test", nargs="*", default=[], help="bộ để chấm, vd urfall nhom")
    ap.add_argument("--loso", default=None, help="chia theo người trên một bộ có tên sN_... (gmdcsa)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5, help="train lại với bấy nhiêu seed, báo trung bình ± độ lệch")
    ap.add_argument("--goc-nhin", type=int, default=0, dest="goc_nhin",
                    help="số bản giả lập camera đặt cao thêm cho mỗi người khi train (0 = tắt)")
    ap.add_argument("--mo-hinh", choices=list(MO_HINH), default="gru", dest="mo_hinh")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.loso:
        videos = doc_bo(args.loso)
        nguoi = sorted({ten.split("_")[0] for ten, _ in videos})
        cac_lan = []
        for seed in range(args.seeds):
            gop = []
            for n in nguoi:
                model = train([v for v in videos if not v[0].startswith(n + "_")], args.epochs, seed, args.device, args.goc_nhin, args.mo_hinh)
                gop += cham([v for v in videos if v[0].startswith(n + "_")], model, args.device)
            cac_lan.append(gop)
        bao_cao(f"{args.loso}, chia theo người/cảnh ({len(nguoi)} lượt, gộp kết quả)", cac_lan, args.mo_hinh)
    if args.train:
        if {"nhom", "cctv"} & set(args.train):
            raise SystemExit("Video nhóm và video CCTV là tập TEST, không được dùng để train")
        videos = [v for bo in args.train for v in doc_bo(bo)]
        print(f"Train trên {', '.join(args.train)}:")
        tests = [bo for bo in args.test if bo not in args.train]
        ket_qua = {bo: [] for bo in tests}
        du_lieu = {bo: doc_bo(bo) for bo in tests}
        for seed in range(args.seeds):
            model = train(videos, args.epochs, seed, args.device, args.goc_nhin, args.mo_hinh)
            for bo in tests:
                ket_qua[bo].append(cham(du_lieu[bo], model, args.device))
        for bo in tests:
            bao_cao(f"Test {bo} (train {'+'.join(args.train)})", ket_qua[bo], args.mo_hinh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
