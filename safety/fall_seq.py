"""Luật ngã theo CHUỖI khung xương (bản C của E1, docs/ke-hoach-paper.md): mô hình GRU nhìn 2 giây tư thế
gần nhất của mỗi người, cộng heuristic "nằm yên".

Thay cho FallRule khi chạy `python -m safety.cli --nga chuoi --fps 10`. Mô hình train bằng
scripts/nga_su_kien.py --luu models/nga_gru.pt (tệp .pt không đưa lên repo). Đo trên CAUCAFall (camera hồng
ngoại góc cao, 49 cú ngã): F1 sự kiện 0,88 so với 0,65 của FallRule.

Một người báo khi: xác suất ngã >= `nguong` liên tục `D` giây (hở tối đa 1 s), trong 1 giây gần nhất tâm khung
xê dịch không quá FallConfig.wide_max_motion lần chiều cao (nằm yên), và đã qua thời gian nghỉ FallConfig.cooldown.
ByteTrack hay đổi mã đúng lúc người chạm sàn, nên mã mới xuất hiện trong 1 s sau khi một mã mất, gần chỗ cũ,
được nối vào người cũ (như noi_ma của scripts/nga_chuoi.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from safety.contracts import DEFAULT_SEVERITY, DetectClass, FrameResult, Incident, IncidentLabel
from safety.rules import FallConfig, fraction_inside

T = 20                     # 2 giây ở 10 khung/giây
TRAI_PHAI = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]   # đổi trái/phải COCO khi lật ảnh
SO_DAC_TRUNG = 17 * 3 + 5
NOI_MA_GIAY = 1.0
HO_GIAY = 1.0              # xác suất tụt dưới ngưỡng thì dừng đếm; vắng mặt tối đa chừng này thì vẫn đếm tiếp
YEN_GIAY = 1.0


def dac_trung(co, kp, bx, t: int, lat: bool = False) -> np.ndarray:
    """Cửa sổ T khung kết thúc ở t (người phải có mặt ở t). Gốc toạ độ: giữa hông (hoặc tâm khung)
    ở khung t; thang đo: khung người cao nhất trong cửa sổ, để mô hình thấy được việc tụt chiều cao."""
    lo = max(0, t - T + 1)
    idx = np.arange(lo, t + 1)
    co_w, kp_w, bx_w = co[idx], kp[idx].copy(), bx[idx].copy()
    if lat:
        kp_w = kp_w[:, TRAI_PHAI]
        kp_w[..., 0] *= -1
        bx_w[:, [0, 2]] = -bx_w[:, [2, 0]]
    k_t, b_t = kp_w[-1], bx_w[-1]
    hong = k_t[[11, 12]]
    goc = hong[:, :2].mean(0) if hong[:, 2].min() >= 0.3 else np.array([(b_t[0] + b_t[2]) / 2, (b_t[1] + b_t[3]) / 2])
    thang = max(float((bx_w[co_w, 3] - bx_w[co_w, 1]).max()), 1.0)
    x = np.zeros((T, SO_DAC_TRUNG), np.float32)
    dong = T - len(idx)
    for j in np.where(co_w)[0]:
        k, b = kp_w[j], bx_w[j]
        x[dong + j, :34] = ((k[:, :2] - goc) / thang).ravel()
        x[dong + j, 34:51] = k[:, 2]
        x[dong + j, 51:56] = ((b[2] - b[0]) / thang, (b[3] - b[1]) / thang,
                              ((b[0] + b[2]) / 2 - goc[0]) / thang, ((b[1] + b[3]) / 2 - goc[1]) / thang, 1.0)
    return x


class GRUNga(nn.Module):
    def __init__(self, an: int = 64):
        super().__init__()
        self.gru = nn.GRU(SO_DAC_TRUNG, an, batch_first=True)
        self.ra = nn.Linear(an, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.ra(h[-1]).squeeze(-1)


def luu(path: str | Path, model: GRUNga, nguong: float, D: float, fps: float) -> None:
    torch.save({"state": model.state_dict(), "nguong": nguong, "D": D, "fps": fps}, path)


def tai(path: str | Path) -> tuple[GRUNga, float, float, float]:
    """(mô hình trên CPU, ngưỡng, D giây, số khung/giây lúc train)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = GRUNga()
    model.load_state_dict(ck["state"])
    model.eval()
    return model, float(ck["nguong"]), float(ck["D"]), float(ck["fps"])


@dataclass
class _Nguoi:
    co: np.ndarray = field(default_factory=lambda: np.zeros(T, bool))
    kp: np.ndarray = field(default_factory=lambda: np.zeros((T, 17, 3), np.float32))
    bx: np.ndarray = field(default_factory=lambda: np.zeros((T, 4), np.float32))
    ts: list = field(default_factory=list)          # giây của các khung có mặt trong cửa sổ, để xét nằm yên
    lan_cuoi: float = -1e9                          # giây cuối cùng thấy người này
    hop_cuoi: np.ndarray | None = None
    dau: float | None = None                        # giây bắt đầu chuỗi xác suất cao
    cuoi_cao: float = -1e9
    nghi_den: float = -1e9


@dataclass
class FallSeqRule:
    camera: str
    model: nn.Module
    nguong: float
    D: float
    config: FallConfig = field(default_factory=FallConfig)
    _nguoi: dict[int, _Nguoi] = field(default_factory=dict, init=False)   # mã người -> trạng thái
    _ma: dict[int, int] = field(default_factory=dict, init=False)         # mã bám vết -> mã người
    _dem: int = field(default=0, init=False)

    @classmethod
    def tu_tep(cls, camera: str, path: str | Path, config: FallConfig | None = None) -> FallSeqRule:
        model, nguong, D, _ = tai(path)
        return cls(camera, model, nguong, D, config or FallConfig())

    def _nguoi_cua(self, track_id: int, hop: np.ndarray, ts: float, dang_co: set[int]) -> int:
        if track_id in self._ma:
            return self._ma[track_id]
        p_moi = None
        for p, ng in self._nguoi.items():
            if p in dang_co or ng.hop_cuoi is None or ts - ng.lan_cuoi > NOI_MA_GIAY:
                continue
            cao = max(ng.hop_cuoi[3] - ng.hop_cuoi[1], hop[3] - hop[1])
            kc = np.hypot(*((ng.hop_cuoi[:2] + ng.hop_cuoi[2:]) / 2 - (hop[:2] + hop[2:]) / 2))
            if kc <= 0.5 * cao:
                p_moi = p
                break
        if p_moi is None:
            p_moi, self._dem = self._dem, self._dem + 1
        self._ma[track_id] = p_moi
        return p_moi

    def update(self, frame: FrameResult) -> list[Incident]:
        cfg, ts = self.config, frame.ts
        ds = [d for d in frame.detections
              if d.cls is DetectClass.PERSON and d.track_id is not None and d.keypoints]
        # Người mà mã cũ vẫn có mặt ở khung này thì không được nối cho mã mới
        dang_co = {self._ma[d.track_id] for d in ds if d.track_id in self._ma}
        hien: dict[int, tuple] = {}
        for d in ds:
            hop = np.array(d.bbox.to_list(), np.float32)
            p = self._nguoi_cua(d.track_id, hop, ts, dang_co)
            dang_co.add(p)
            hien[p] = (d, hop)
        for ng in self._nguoi.values():          # trượt cửa sổ một khung cho mọi người
            ng.co = np.roll(ng.co, -1)
            ng.kp = np.roll(ng.kp, -1, 0)
            ng.bx = np.roll(ng.bx, -1, 0)
            ng.co[-1] = False
        for p, (d, hop) in hien.items():
            ng = self._nguoi.setdefault(p, _Nguoi())
            ng.co[-1], ng.bx[-1] = True, hop
            ng.kp[-1] = [(k.x, k.y, k.conf) for k in d.keypoints]
            ng.ts = [t for t in ng.ts if ts - t <= YEN_GIAY] + [ts]
            ng.lan_cuoi, ng.hop_cuoi = ts, hop
        if not hien:
            self._don(ts)
            return []
        x = torch.tensor(np.stack([dac_trung(self._nguoi[p].co, self._nguoi[p].kp, self._nguoi[p].bx, T - 1)
                                   for p in hien]))
        with torch.no_grad():
            xs = torch.sigmoid(self.model(x)).numpy()
        out = []
        for (p, (d, hop)), xac in zip(hien.items(), xs):
            ng = self._nguoi[p]
            loai = any(fraction_inside(d.bbox, z.to_bbox(frame.width, frame.height)) >= cfg.min_inside
                       for z in cfg.exclude)
            if xac < self.nguong or loai:
                ng.dau = None
                continue
            if ng.dau is None or ts - ng.cuoi_cao > HO_GIAY:
                ng.dau = ts
            ng.cuoi_cao = ts
            if ts - ng.dau < self.D or ts < ng.nghi_den or not self._nam_yen(ng):
                continue
            ng.nghi_den = ts + cfg.cooldown
            out.append(Incident(
                camera=self.camera, label=IncidentLabel.FALL, severity=DEFAULT_SEVERITY[IncidentLabel.FALL],
                score=float(xac), ts=ts, sub_label=f"ID {d.track_id} - mô hình chuỗi",
                track_id=d.track_id,
            ))
        self._don(ts)
        return out

    def streak_of(self, track_id: int) -> SimpleNamespace | None:
        """Chuỗi xác suất cao của một mã bám vết, cùng dạng FallRule.streak_of để --show vẽ được."""
        ng = self._nguoi.get(self._ma.get(track_id, -1))
        if ng is None:
            return None
        da_bao = ng.nghi_den - self.config.cooldown
        return SimpleNamespace(since=ng.dau, last_hit=ng.cuoi_cao if ng.dau is not None else None,
                               last_alert=da_bao if ng.nghi_den > -1e8 else None)

    def _nam_yen(self, ng: _Nguoi) -> bool:
        n = len(ng.ts)                            # số khung có mặt trong YEN_GIAY gần nhất, nằm cuối cửa sổ
        b = ng.bx[ng.co][-n:]
        tam = (b[:, :2] + b[:, 2:]) / 2
        cao = ng.bx[-1, 3] - ng.bx[-1, 1]
        return np.ptp(tam[:, 0]) + np.ptp(tam[:, 1]) <= self.config.wide_max_motion * cao

    def _don(self, ts: float) -> None:
        """Bỏ người vắng quá lâu (hết cửa sổ, hết thời gian nghỉ) để bộ nhớ không phình khi chạy dài."""
        giu = max(self.config.cooldown, 10.0)
        for p in [p for p, ng in self._nguoi.items() if ts - ng.lan_cuoi > giu and ts > ng.nghi_den]:
            del self._nguoi[p]
        self._ma = {m: p for m, p in self._ma.items() if p in self._nguoi}
