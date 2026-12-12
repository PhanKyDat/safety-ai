r"""Trích chuỗi khung xương theo mã bám vết từ video có nhãn ngã (bước đầu của E1, docs/ke-hoach-paper.md).

Chạy đúng mô hình tư thế + ByteTrack mà module dùng (SafetyPipeline), lấy --fps khung mỗi giây,
ghi mỗi video một tệp .npz để train mô hình ngã theo chuỗi mà không phải chạy lại YOLO.

    .venv\Scripts\python.exe scripts\trich_khung_xuong.py urfall data\public\urfall
    .venv\Scripts\python.exe scripts\trich_khung_xuong.py nhom data\videos_test
    .venv\Scripts\python.exe scripts\trich_khung_xuong.py cctv data\videos_cctv
    .venv\Scripts\python.exe scripts\trich_khung_xuong.py gmdcsa data\public\gmdcsa24
    .venv\Scripts\python.exe scripts\trich_khung_xuong.py le2i data\public\le2i\FallDataset.zip
    .venv\Scripts\python.exe scripts\trich_khung_xuong.py cauca "%USERPROFILE%\Downloads\Dataset CAUCAFall.zip"

Nguồn:
  urfall  UR Fall (camera 0): lấy nửa phải ảnh (nửa trái là ảnh độ sâu), nhãn từng khung của tác giả.
  nhom    Video tự quay của nhóm, nhãn đoạn trong nhan.csv (cột nhan = fall). Đây là video TEST:
          không bao giờ dùng để train hay chọn ngưỡng.
  cctv    Video quay bằng CCTV thầy cho mượn (E4, docs/quay-cctv.md): cùng định dạng nhan.csv với nhom, tên
          tệp bắt đầu bằng mã người (n1_nga_01_ngay.mp4) để chia theo người. Hiện chỉ dùng để TEST.
  gmdcsa  GMDCSA24 (Alam và cộng sự 2024, MIT): 4 người, Subject N/{Fall,ADL}/NN.mp4, nhãn đoạn trong
          Fall.csv/ADL.csv dạng "Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]". Tên tệp ra: sN_fall_NN, sN_adl_NN.
  le2i    Le2i (Charfi và cộng sự 2013, CC BY-NC-SA): đọc thẳng FallDataset.zip, không giải nén. Chỉ 4 cảnh có
          nhãn (Coffee_room_01/02, Home_01/02); mỗi video một .txt, 2 dòng đầu là khung bắt đầu, kết thúc ngã
          (0 0 = không ngã). 3 tệp thiếu 2 dòng đó thì bỏ. Tên ra: <cảnh>_vNN (coffee1, coffee2, home1, home2)
          để --loso chia theo cảnh (bộ này không ghi mã người).
  cauca   CAUCAFall (Eraso và cộng sự 2022, CC BY 4.0): camera hồng ngoại góc cao, 10 người x 10 hành động.
          Đọc thẳng zip; mỗi khung một casNNN.txt dạng YOLO, lớp 0 nofall, 1 fall (từ lúc ngã tới hết
          video). Tệp nhãn thứ k (theo số) ứng với khung k; video lệch số tệp nhãn quá 2 khung thì bỏ.
          Tên ra: sN_<hanh_dong> để --loso chia theo người.

Nhãn từng khung, thống nhất cho mọi bộ:
  0 bình thường · 1 đang ngã (chuyển tiếp) · 2 đã ngã, nằm dưới sàn
  3 nằm chủ động (nằm xuống giường, ghế, sàn có chủ ý: KHÔNG phải ngã) · -1 không có nhãn
UR Fall: video ngã -1 -> 0, 0 -> 1, 1 -> 2; video sinh hoạt -1 -> 0, còn 0 (đang nằm xuống) và 1 (nằm) -> 3.
Bộ nhóm chỉ ghi một đoạn "fall" gồm cả lúc ngã lẫn nằm, nên cả đoạn là 2. GMDCSA24 cũng vậy (đoạn
Falling kéo tới hết video) nên Fall*/Falling* -> 2; Sleeping -> 3; hoạt động khác -> 0; giây không có đoạn nào -> -1.
CAUCAFall: fall -> 2, nofall -> 0, khung thiếu tệp nhãn hoặc tệp rỗng -> -1.
Le2i: trước khung bắt đầu -> 0, từ bắt đầu tới trước kết thúc -> 1, từ kết thúc trở đi (nằm dưới sàn) -> 2.

Mỗi .npz:
  frame (F,)  số khung gốc (đếm từ 1) · ts (F,) giây · label (F,) · size (2,) rộng, cao
  det_i (N,)  chỉ số vào frame của từng người · track (N,) mã bám vết, -1 nếu chưa có
  box (N,4)   x1,y1,x2,y2 · conf (N,) · kp (N,17,3) x, y, độ tin cậy
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from safety.contracts import DetectClass
from safety.pipeline import SafetyPipeline


def nhan_urfall(folder: Path) -> dict[str, dict[int, int]]:
    doi = {"falls": {-1: 0, 0: 1, 1: 2}, "adls": {-1: 0, 0: 3, 1: 3}}
    out: dict[str, dict[int, int]] = {}
    for loai in ("falls", "adls"):
        with open(folder / f"urfall-cam0-{loai}.csv", newline="") as f:
            for row in csv.reader(f):
                out.setdefault(row[0], {})[int(row[1])] = doi[loai][int(row[2])]
    return out


def nhan_nhom(folder: Path) -> dict[str, list[tuple[float, float]]]:
    """Tên tệp -> các đoạn ngã (giây). Video có trong nhan.csv mà không có đoạn ngã -> danh sách rỗng."""
    out: dict[str, list[tuple[float, float]]] = {}
    with open(folder / "nhan.csv", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            doan = out.setdefault(row["tep"], [])
            if row["nhan"] == "fall":
                doan.append((float(row["bat_dau_giay"]), float(row["ket_thuc_giay"])))
    return out


def nhan_gmdcsa(folder: Path) -> dict[Path, list[tuple[float, float, int]]]:
    """Đường dẫn video -> các đoạn (bắt đầu, kết thúc, nhãn)."""
    out: dict[Path, list[tuple[float, float, int]]] = {}
    for bang in sorted(folder.glob("Subject */*.csv")):
        with open(bang, newline="", encoding="utf-8-sig", errors="replace") as f:
            for row in csv.reader(f):
                if not row or row[0].startswith("File"):
                    continue
                doan = []
                for ten, a, b in re.findall(r"([A-Za-z][^\[;:]*?)\s*\[\s*([\d.]+)\s*(?:to)?\s*([\d.]+)\s*\]", row[-1]):
                    nhan = 2 if ten.lower().startswith("fall") else 3 if ten.lower().startswith("sleep") else 0
                    doan.append((float(a), float(b), nhan))
                # 2 dòng của Subject 4 ghi "Falling (FW); Sitting[0 to 1.7]": đoạn ngã không có giờ, là phần còn lại của video
                if bang.stem == "Fall" and not any(n == 2 for *_, n in doan):
                    doan.append((max((y for _, y, _ in doan), default=0.0), float("inf"), 2))
                out[bang.parent / bang.stem / row[0].strip()] = doan
    return out


LE2I_CANH = {"Coffee_room_01": "coffee1", "Coffee_room_02": "coffee2", "Home_01": "home1", "Home_02": "home2"}


def le2i_video(goc: Path):
    """Duyệt video Le2i có nhãn trong zip ngoài: (tên ra, bytes video, khung bắt đầu, khung kết thúc)."""
    with zipfile.ZipFile(goc) as z:
        for canh, ngan in LE2I_CANH.items():
            with zipfile.ZipFile(z.open(f"{canh}.zip")) as zc:
                ten_tep = zc.namelist()
                for txt in sorted(t for t in ten_tep if t.endswith(".txt")):
                    dong = zc.read(txt).decode("latin1").split()
                    if len(dong) < 2 or not (dong[0].isdigit() and dong[1].isdigit()):
                        print(f"Bỏ {canh}/{Path(txt).name}: thiếu dòng khung bắt đầu/kết thúc")
                        continue
                    so = re.search(r"\((\d+)\)", txt).group(1)
                    avi = [t for t in ten_tep if t.endswith(f"video ({so}).avi")]
                    if len(avi) != 1:
                        print(f"Bỏ {canh}/{Path(txt).name}: không thấy đúng một video")
                        continue
                    yield f"{ngan}_v{int(so):02d}", zc.read(avi[0]), int(dong[0]), int(dong[1])


def cauca_video(goc: Path):
    """Duyệt video CAUCAFall trong zip: (tên ra, bytes video, {khung: nhãn})."""
    with zipfile.ZipFile(goc) as z:
        ten_tep = z.namelist()
        for avi in sorted(t for t in ten_tep if t.lower().endswith(".avi")):
            thu_muc = avi.rsplit("/", 1)[0]
            so_txt = {}
            for t in ten_tep:
                # tên tệp nhãn dạng cas100001.txt hoặc cfs1-00001.txt
                m = re.fullmatch(re.escape(thu_muc) + r"/[a-z]+(?:\d+-)?(\d+)\.txt", t)
                if m:
                    so_txt[int(m.group(1))] = t
            if not so_txt:
                print(f"Bỏ {avi}: không có tệp nhãn")
                continue
            du_lieu = z.read(avi)
            goc_so = min(so_txt) - 1
            nhan = {}
            for so, t in so_txt.items():
                dong = z.read(t).decode().split()
                nhan[so - goc_so] = {"1": 2, "0": 0}.get(dong[0], -1) if dong else -1
            nguoi = re.search(r"Subject\.(\d+)", avi).group(1)
            hanh_dong = thu_muc.rsplit("/", 1)[1].lower().replace(" ", "_")
            yield f"s{nguoi}_{hanh_dong}", du_lieu, nhan


def nhan_le2i(idx: int, dau: int, cuoi: int) -> int:
    if dau == 0 and cuoi == 0:
        return 0
    return 0 if idx < dau else 1 if idx < cuoi else 2


def nhan_theo_doan(doan: list[tuple[float, float, int]], ts: float) -> int:
    # Hai đoạn giáp nhau (vd Sitting[0 to 3.4]; Falling[3.4 to 6]) thì lấy đoạn sau: nghiêng về phía ngã
    hop = [n for a, b, n in doan if a <= ts <= b]
    return hop[-1] if hop else -1


def trich(path: Path, cam: str, pipeline: SafetyPipeline, fps: float, nua_phai: bool, nhan_khung):
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))
    frames, tss, labels = [], [], []
    det_i, track, box, conf, kp = [], [], [], [], []
    size = (0, 0)
    idx = 0
    while True:
        ok, raw = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - 1) % step:
            continue
        img = raw[:, raw.shape[1] // 2:].copy() if nua_phai else raw
        ts = (idx - 1) / src_fps
        (result,) = pipeline.process_batch([(cam, ts, img)])
        size = (result.width, result.height)
        k = len(frames)
        frames.append(idx)
        tss.append(ts)
        labels.append(nhan_khung(idx, ts))
        for d in result.detections:
            if d.cls is not DetectClass.PERSON or d.keypoints is None:
                continue
            det_i.append(k)
            track.append(-1 if d.track_id is None else d.track_id)
            box.append((d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2))
            conf.append(d.conf)
            kp.append([(p.x, p.y, p.conf) for p in d.keypoints])
    cap.release()
    return dict(
        frame=np.array(frames, np.int32), ts=np.array(tss, np.float32), label=np.array(labels, np.int8),
        size=np.array(size, np.int32), det_i=np.array(det_i, np.int32), track=np.array(track, np.int32),
        box=np.array(box, np.float32).reshape(-1, 4), conf=np.array(conf, np.float32),
        kp=np.array(kp, np.float32).reshape(-1, 17, 3),
    )


def in_ket_qua(ten: str, d: dict) -> None:
    co_nguoi = len(set(d["det_i"].tolist()))
    print(f"{ten}: {len(d['frame'])} khung, {co_nguoi} khung có người, {len(set(d['track'].tolist()) - {-1})} mã, "
          f"đang ngã {int((d['label'] == 1).sum())}, đã ngã {int((d['label'] == 2).sum())}, "
          f"nằm chủ động {int((d['label'] == 3).sum())}")


def chay_zip(args, out: Path) -> int:
    """Le2i và CAUCAFall: đọc video từ zip ra một tệp tạm, không giải nén cả bộ."""
    # (tên, bytes video, hàm nhãn, khung cuối có nhãn hoặc None nếu không cần soát)
    if args.nguon == "le2i":
        cac_video = ((ten, du_lieu, lambda idx, ts, dau=dau, cuoi=cuoi: nhan_le2i(idx, dau, cuoi), None)
                     for ten, du_lieu, dau, cuoi in le2i_video(args.folder))
    else:
        cac_video = ((ten, du_lieu, lambda idx, ts, nhan=nhan: nhan.get(idx, -1), max(nhan))
                     for ten, du_lieu, nhan in cauca_video(args.folder))
    pipeline = SafetyPipeline(model=args.model, camera="trich", device=args.device)
    tong, n = time.time(), 0
    with tempfile.TemporaryDirectory() as tam:
        tam_avi = Path(tam) / "v.avi"
        for i, (ten, du_lieu, nhan_khung, cuoi_nhan) in enumerate(cac_video):
            tam_avi.write_bytes(du_lieu)  # cv2 chỉ đọc được từ đường dẫn
            if cuoi_nhan is not None:
                cap = cv2.VideoCapture(str(tam_avi))
                so_khung = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                if abs(cuoi_nhan - so_khung) > 2:
                    print(f"Bỏ {ten}: {so_khung} khung nhưng nhãn tới khung {cuoi_nhan}")
                    continue
            d = trich(tam_avi, f"v{i}", pipeline, args.fps, False, nhan_khung)
            np.savez_compressed(out / f"{ten}.npz", **d)
            in_ket_qua(ten, d)
            n += 1
    print(f"Xong {n} video trong {time.time() - tong:.0f} s -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Trích chuỗi khung xương theo mã bám vết từ video có nhãn ngã")
    ap.add_argument("nguon", choices=["urfall", "nhom", "cctv", "gmdcsa", "le2i", "cauca"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="mặc định data/khung_xuong/<nguon>")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--model", default="yolo26n-pose.pt")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    out = args.out or Path("data/khung_xuong") / args.nguon
    out.mkdir(parents=True, exist_ok=True)
    if args.nguon in ("le2i", "cauca"):
        return chay_zip(args, out)
    if args.nguon == "urfall":
        nhan = nhan_urfall(args.folder)
        videos = sorted(args.folder.glob("fall-*-cam0.mp4")) + sorted(args.folder.glob("adl-*-cam0.mp4"))
    elif args.nguon in ("nhom", "cctv"):
        doan_nga = nhan_nhom(args.folder)
        videos = [args.folder / ten for ten in sorted(doan_nga)]
    else:
        doan_gmd = nhan_gmdcsa(args.folder)
        videos = sorted(v for v in doan_gmd if v.exists())
        thieu = [v for v in doan_gmd if not v.exists()]
        if thieu:
            print(f"Cảnh báo: {len(thieu)} dòng nhãn không có video, vd {thieu[0]}")
    if not videos:
        print(f"Không thấy video nào trong {args.folder}")
        return 1

    pipeline = SafetyPipeline(model=args.model, camera="trich", device=args.device)
    tong = time.time()
    for i, video in enumerate(videos):
        if args.nguon == "urfall":
            ten = video.name.replace("-cam0.mp4", "")
            lab = nhan.get(ten, {})
            nhan_khung = lambda idx, ts, lab=lab: lab.get(idx, -1)
        elif args.nguon == "gmdcsa":
            ten = f"s{video.parent.parent.name.split()[-1]}_{video.parent.name.lower()}_{video.stem}"
            nhan_khung = lambda idx, ts, doan=doan_gmd[video]: nhan_theo_doan(doan, ts)
        else:
            ten = video.stem
            doan = doan_nga[video.name]
            nhan_khung = lambda idx, ts, doan=doan: 2 if any(a <= ts <= b for a, b in doan) else 0
        # Mỗi video một tên camera để có bộ bám vết riêng, mã người không nối giữa hai video
        d = trich(video, f"v{i}", pipeline, args.fps, args.nguon == "urfall", nhan_khung)
        np.savez_compressed(out / f"{ten}.npz", **d)
        in_ket_qua(ten, d)
    print(f"Xong {len(videos)} video trong {time.time() - tong:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
