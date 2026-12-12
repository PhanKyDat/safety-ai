# Kế hoạch bài báo khoa học (sau thực tập)

Thầy yêu cầu (10/12/2026): thay cách nhận diện **từng khung** bằng mô hình **nhiều khung / theo video** kèm
heuristic; nâng F1, AUROC, AUPRC; kết nối camera CCTV thật qua máy tính hoặc wifi; nâng cấp mô hình AI.
Chưa có hạn nộp. **Họp với thầy 2 tuần một lần**, mỗi lần mang số đo mới.

## Câu hỏi của bài báo

Hệ thống hiện tại: YOLO chỉ nhìn **một khung**, phần thời gian là **luật viết tay** (ByteTrack + "vi phạm
liên tục 3 s", "lửa 6/10 khung", "nằm yên 3 s"). Bài báo so ba bản trên **cùng** dữ liệu test:

| Bản | Cách làm |
|---|---|
| **A** (baseline) | Hệ thống hiện tại: YOLO từng khung + luật viết tay |
| **B** | Mô hình **học** từ chuỗi khung theo từng mã bám vết |
| **C** (đề xuất) | B + heuristic làm lớp lọc cuối (nằm yên, tụt chiều cao, vùng loại trừ...) |

Bảng A → B → C chính là phần ablation của bài.

## Bốn thí nghiệm

Ưu tiên khi thiếu thời gian: **E1 → E4 → E2 → E3**.

### E1 – Ngã theo chuỗi khung xương (Đạt)

- Đầu vào: chuỗi 17 điểm khớp của một người (theo mã ByteTrack), cửa sổ 2–3 s ở 10 khung/s.
  Chuẩn hoá theo khung người để không phụ thuộc vị trí, cỡ ảnh.
- Mô hình: GRU/TCN nhỏ (bản nhẹ) và ST-GCN (chuẩn trong các bài ngã dựa trên khung xương).
- Dữ liệu train: UR Fall và bộ ngã công khai khác (Le2i, UP-Fall: **kiểm tra giấy phép, cách tải trước**).
- Test: chia theo **người** (cùng một người không nằm cả train lẫn test); thử chéo bộ (train bộ này, test
  bộ kia); video góc cao của nhóm và video CCTV mới.
- Kết quả 11–12/12 (GRU trên khung xương; train UR Fall, GMDCSA24, Le2i, CAUCAFall; 5 seed, bootstrap theo video):
  - CAUCAFall (camera hồng ngoại góc cao, 49 cú ngã, không dùng để train): F1 sự kiện A 0,65 → B 0,90, C 0,88;
    hiệu có ý nghĩa thống kê.
  - Video nhóm (6 cú ngã): AUPRC từng khung A 0,31 → B 0,79 (có ý nghĩa); F1 sự kiện A 0,80, C 0,79 (chưa phân
    thắng thua, và ngưỡng của A từng chỉnh tay trên chính các video này).
  - Bản C chạy trực tuyến trong module (`--nga chuoi --fps 10`, `safety/fall_seq.py`), tốn ~1 ms/camera/khung.
  - Còn thiếu: video CCTV có nhiều cú ngã, xem [quay-cctv.md](quay-cctv.md).
  - Script: `scripts/trich_khung_xuong.py`, `scripts/nga_chuoi.py` (từng khung), `scripts/nga_su_kien.py` (sự kiện).

### E2 – Kiểm tra cháy/khói theo thời gian (Trường)

- YOLO đề xuất vùng → chuỗi ảnh cắt vùng đó qua vài giây → bộ phân loại theo thời gian. Lửa thật chập
  chờn, khói bốc và lan; đèn pha, đèn trần đứng yên. Nhắm thẳng vào báo nhầm do đèn (lửa hiện P 83%).
- Heuristic thử kèm: tần số chập chờn, độ biến thiên diện tích vùng, hướng chuyển động của khói.
- **FIRESENSE chỉ để test** (như trước). Video để train lấy bộ khác (ví dụ MIVIA fire/smoke: kiểm tra giấy
  phép). Không quay lửa thật trong nhà.

### E3 – Đồ bảo hộ theo lượt bám vết (Trường)

- Bộ phân loại vùng đầu 3 lớp: mũ bảo hộ / mũ thường / đầu trần (hiện mũ thường bị nhận là mũ bảo hộ;
  lớp `no_helmet` của mô hình mAP50 0,20).
- Gộp kết quả từng khung theo cả lượt bám vết (bỏ phiếu có trọng số hoặc mô hình chuỗi nhỏ) thay vì đếm 3 s.
- Hiện tại: thiếu mũ F1 85,7% (6/8), thiếu áo 100% (7/7) — tốt nhưng **quá ít sự cố** để kết luận.

### E4 – Triển khai trên camera CCTV thật (Uy)

- Camera CCTV **thầy cho mượn**. Khi nhận: hỏi hãng, mẫu, tài khoản quản trị, có RTSP/ONVIF không (hoặc qua đầu ghi); nối vào Frigate qua LAN và qua wifi. Module không đổi,
  chỉ đổi địa chỉ luồng trong `frigate/config.yml` (không commit file này: có mật khẩu camera).
- Đo: khung/giây, độ trễ từ lúc xảy ra tới lúc có cảnh báo, số lần mất luồng và tự nối lại, ban đêm hồng ngoại.
- Quay tập test ngã bằng chính camera này theo [quay-cctv.md](quay-cctv.md): 4 người, 24 cú ngã, 24 đoạn dễ nhầm,
  30 phút sinh hoạt bình thường.

## Nguồn dữ liệu train cho E2, E3 (đã kiểm tra 10/12/2026)

Tải về `data/` (đã gitignore), không đưa lên repo. Ghi trích dẫn tác giả yêu cầu vào bài.

| Bộ | Dùng cho | Nội dung | Tải | Giấy phép |
|---|---|---|---|---|
| [MIVIA Fire Detection](https://mivia.unisa.it/datasets) | E2 | 31 video: 14 có lửa/khói, 17 dễ nhầm (vật đỏ, mây, hơi nước) | Trang datasets, nút tải 984 MB | Creative Commons (trang ghi) |
| [MIVIA Smoke Detection](https://mivia.unisa.it/datasets) | E2 | 149 video ~15 phút (>35 giờ), ngoài trời, nhiều nguồn dễ nhầm (lóa ống kính, hoàng hôn, mây) | Như trên, 919 MB | Creative Commons |
| [MIVIA LFDN](https://mivia.unisa.it/datasets) | Train lại YOLO cháy | 36.554 ảnh có hộp lửa/khói, **4.154 ảnh âm có đèn pha, lóa, phản chiếu** (đúng lỗi báo nhầm của mình) | Như trên | Creative Commons |
| [LFVR](https://github.com/yunyi9/LFVR) | E2 (nếu cần nhiều) | Bộ video nhận dạng lửa lớn (~11,5 nghìn clip theo bài báo) | Ký EULA, gửi email tác giả lấy mật khẩu; tải qua Baidu | EULA |
| [FiSmo](https://github.com/mtcazzolato/dsw2017) | E2 (dự phòng) | Ảnh + video lửa/khói gom từ nhiều nguồn | Google Drive (3 phần) | Repo ghi GPL-3.0, chưa rõ áp cho dữ liệu |
| [GDUT-HWD](https://github.com/wujixiu/helmet-detection/tree/master/hardhat-wearing-detection) | E3 | 3.174 ảnh công trường, mũ 4 màu + đầu trần (`none`) | Google Drive hoặc Baidu (link trong README) | Repo Apache-2.0 |
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | E3, lớp **mũ thường** | Lớp có hộp: Hat, Fedora, Cowboy hat, Sun hat, Sombrero, Human head | Tải theo lớp bằng FiftyOne | Nhãn CC BY 4.0, ảnh ghi CC BY 2.0 |
| SHWD (đã có ở `data/public/shwd`) | E3 | Mũ bảo hộ / đầu trần | – | – |

Lưu ý:

- **Chống rò dữ liệu test:** FiSmo, MIVIA, LFVR gom video từ nhiều nguồn, có thể trùng FIRESENSE. Trước khi
  train phải loại mọi video trùng FIRESENSE (so tên, thời lượng, ảnh khung đầu).
- Không bộ nào có **mũ bảo hiểm xe máy, mũ lưỡi trai, nón lá** kiểu Việt Nam, mà đây là thứ dễ nhầm với mũ
  bảo hộ nhất ở xưởng mình. Tự quay thêm ít ảnh đội các loại này (người đóng đồng ý).
- Bài phải đọc cho E2: Gragnaniello và cộng sự (2025), *FLAME: fire detection in videos combining a deep
  neural network with a model-based motion analysis*, Neural Computing and Applications 37(8). Cùng hướng
  "mạng nơ-ron + phân tích chuyển động" với bản C của mình: phải so hoặc nói rõ khác ở đâu.

## Quy tắc đánh giá (phản biện sẽ soi)

1. Không chọn ngưỡng, không train trên video test. Ngưỡng chọn trên tập dò riêng.
2. Chia theo người/cảnh, không chia ngẫu nhiên theo khung (khung liền nhau gần giống hệt nhau).
3. Báo F1 theo sự cố, AUROC/AUPRC theo đoạn 2 s **kèm mức ngẫu nhiên**; thêm **khoảng tin cậy 95%
   (bootstrap)** vì số sự cố còn ít.
4. Báo cả **số báo nhầm mỗi giờ** trên video không có sự cố (con số người vận hành quan tâm).
5. Ba bản A/B/C chấm bằng cùng một script, cùng dữ liệu.

## Máy chạy

| Việc | Máy |
|---|---|
| E1 (chuỗi khung xương, rất nhẹ), bộ phân loại vùng đầu cỡ nhỏ, chấm điểm | Laptop Đạt (RTX 3050 Ti 4 GB) |
| Train lại YOLO (PPE v3), bộ kiểm tra cháy theo video | Máy Uy (RTX 3060 12 GB); dự phòng Colab |

Laptop 4 GB **không** vừa train vừa chạy Frigate + module: train xong mới đo.

## Mốc 2 tuần (theo lịch họp thầy)

| Đợt | Đạt | Trường | Uy |
|---|---|---|---|
| **1** | Bộ đệm chuỗi khung xương theo mã bám vết; trích khung xương UR Fall (+ bộ khác nếu tải được); chạy lại bản A trên mọi bộ để chốt số baseline; GRU bản đầu | Tìm và kiểm giấy phép: video lửa/khói để train, ảnh đầu trần/mũ thường; danh sách 10–15 bài liên quan | Nhận CCTV thầy cho mượn, nối vào Frigate (LAN + wifi); kịch bản quay test (cảnh, số lần, người đóng đồng ý) |
| **2** | ST-GCN/TCN, thử chéo bộ; thêm heuristic (bản C); mở rộng `evaluate_videos.py` chấm A/B/C + khoảng tin cậy | Train bộ phân loại vùng đầu (E3) và bộ kiểm tra cháy bản đầu (E2) trên máy Uy | Quay video test chính thức bằng CCTV góc cao + ghi đáp án `.csv`; đo E4 |
| **3** | Ghép mô hình mới vào pipeline, chạy đủ bảng kết quả | Hoàn thiện E2, E3; chỉ số cấp mô hình (P/R/mAP, ma trận nhầm lẫn) | Đo E4 đủ (ngày/đêm, LAN/wifi); hỗ trợ train |
| **4** | Viết Phương pháp, Thí nghiệm; ghép bản nháp | Viết Nghiên cứu liên quan, Dữ liệu | Viết Kiến trúc hệ thống, Triển khai |

## Còn phải hỏi thầy

- Nơi nộp (hội nghị hay tạp chí nào), tiếng Anh hay tiếng Việt, số trang.
- Hạn nộp.

## An toàn, đạo đức

- Không đốt lửa thật để quay; video lửa lấy từ bộ công khai.
- Người đóng vai đồng ý trước khi quay; mặt được làm mờ khi đưa ảnh vào bài.
- Video, dataset, trọng số không đưa lên repo (repo public).
