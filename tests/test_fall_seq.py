"""Kiểm thử luật ngã theo chuỗi (safety/fall_seq.py) bằng mô hình giả trả xác suất cố định, không cần tệp .pt.

    .venv\\Scripts\\python.exe -m pytest tests -q
"""

import torch
from torch import nn

from safety.contracts import BBox, FrameResult, IncidentLabel
from safety.fall_seq import FallSeqRule, GRUNga, luu
from safety.incidents import IncidentProcessor
from test_fall_rule import LYING, T0, frames, person, run


class MoHinhGia(nn.Module):
    def __init__(self, logit: float):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        return torch.full((len(x),), self.logit)


def luat(logit=5.0):
    return FallSeqRule("xuong_han", MoHinhGia(logit), nguong=0.7, D=2.0)


def test_nam_yen_xac_suat_cao_du_D_giay_thi_bao():
    out = run(luat(), frames([LYING] * 40, fps=10.0))
    assert len(out) == 1
    assert out[0].label is IncidentLabel.FALL and out[0].track_id == 1
    assert abs(out[0].ts - (T0 + 2.0)) < 1e-6


def test_xac_suat_thap_thi_khong_bao():
    assert run(luat(-5.0), frames([LYING] * 40, fps=10.0)) == []


def test_dang_di_chuyen_thi_chua_bao():
    seq = [FrameResult("xuong_han", T0 + i / 10, 640, 360,
                       (person(LYING, box=BBox(100 + 8 * i, 200, 300 + 8 * i, 300)),)) for i in range(40)]
    assert run(luat(), seq) == []


def test_doi_ma_luc_cham_san_van_noi_nguoi_cu():
    seq = frames([LYING] * 15, fps=10.0) + frames([LYING] * 25, start=T0 + 1.5, fps=10.0, track_id=7)
    out = run(luat(), seq)
    assert len(out) == 1 and out[0].track_id == 7
    assert abs(out[0].ts - (T0 + 2.0)) < 1e-6          # không đếm lại từ đầu khi đổi mã


def test_nam_lau_chi_bao_mot_lan_trong_thoi_gian_nghi():
    assert len(run(luat(), frames([LYING] * 400, fps=10.0))) == 1


def test_incident_processor_dung_tep_mo_hinh(tmp_path):
    path = tmp_path / "nga.pt"
    luu(path, GRUNga(), 0.7, 2.0, 10.0)
    proc = IncidentProcessor("xuong_han", snapshot_dir=None, fall_model=path)
    assert isinstance(proc.fall, FallSeqRule) and proc.fall.D == 2.0


def test_streak_of_cho_show_ve_duoc():
    rule = luat()
    assert rule.streak_of(1) is None
    run(rule, frames([LYING] * 25, fps=10.0))
    s = rule.streak_of(1)
    assert s.since == T0 and s.last_alert is not None and abs(s.last_alert - (T0 + 2.0)) < 1e-6
