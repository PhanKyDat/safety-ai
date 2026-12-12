# Quay video ngã bằng CCTV (E4, tập test cho E1)

Mục đích: có đủ cú ngã **quay bằng camera thật, góc cao** để biết luật ngã mới (bản C, `--nga chuoi`) có hơn
luật cũ (bản A) ngoài hiện trường hay không. Hiện video nhóm chỉ có 6 cú ngã nên khoảng tin cậy quá rộng, chưa
kết luận được (xem `docs/ke-hoach-paper.md`, mục E1). Cần **ít nhất 24 cú ngã và chừng ấy đoạn dễ nhầm**.

Video này là **tập TEST**: không bao giờ dùng để train hay chọn ngưỡng (script từ chối nếu đem đi train).

## 1. Đặt camera

- Treo cao 2,5–3 m, nhìn chéo xuống như camera nhà xưởng. Ghi lại chiều cao và góc nghiêng (chụp một tấm ảnh
  chỗ đặt camera), để viết vào bài.
- Giữ nguyên vị trí camera suốt buổi quay. Đổi chỗ thì ghi rõ ở cột `ghi_chu`.
- Độ phân giải và khung/giây để mặc định của camera (thường 1080p hoặc 720p, 15–25 khung/giây). Ghi lại thông số.
- Quay cả ban ngày và **ban đêm bằng hồng ngoại** (tắt đèn), khoảng 1/3 số đoạn là ban đêm.

Lấy video ra: xuất từ đầu ghi / thẻ nhớ của camera, hoặc ghi từ luồng RTSP bằng Frigate (bật `record`) hay
ffmpeg, ví dụ đoạn 60 giây:

```powershell
ffmpeg -rtsp_transport tcp -i "rtsp://<tài khoản>:<mật khẩu>@<ip camera>:554/<đường dẫn luồng>" -c copy -t 60 n1_nga_01_ngay.mp4
```

Không dán địa chỉ có mật khẩu vào tài liệu, tin nhắn nhóm hay repo.

## 2. An toàn và đồng ý

- Ngã **trên nệm** (nệm tập, nệm mỏng trải sàn), không ngã trên nền cứng. Có người đứng gần đỡ.
- Không quay người đang thật sự bị thương. Không cần diễn quá mạnh: ngã nhẹ nhưng **nằm yên sau đó** là đủ.
- Người đóng phải đồng ý được quay và được dùng video cho bài báo (nhắn đồng ý là đủ, lưu lại).
- Video không đưa lên repo (thư mục `data/` đã gitignore), chỉ để trên Drive nhóm. Ảnh đưa vào bài thì làm mờ mặt.

## 3. Danh sách cảnh

Ít nhất **4 người** (mã `n1`…`n4`), để sau này chia theo người được. Mỗi người quay đủ bảng dưới.
Mỗi đoạn dài 30–90 s: đầu đoạn đi lại bình thường ~5 s, rồi mới tới hành động.

**6 cú ngã mỗi người** (sau khi ngã **nằm yên ít nhất 10 s**; một nửa số đoạn thì sau đó đứng dậy, đi tiếp):

| Mã cảnh | Cú ngã | Ghi chú |
|---|---|---|
| `nga_truoc` | Vấp, ngã sấp về phía trước | |
| `nga_sau` | Trượt chân, ngã ngửa ra sau | |
| `nga_ben` | Ngã nghiêng sang trái hoặc phải | |
| `nga_ghe` | Trượt khỏi ghế / bậc thấp xuống sàn | |
| `nga_khuyu` | Khuỵu xuống từ từ (như choáng, ngất) | Chậm, khó nhất cho luật |
| `nga_doc` | Đi **về phía camera hoặc ra xa camera** rồi ngã dọc theo hướng nhìn | Người nằm bị co ngắn trên hình, luật cũ hay sót |

**6 đoạn dễ nhầm mỗi người** (không phải ngã, nhưng tư thế giống ngã):

| Mã cảnh | Hành động |
|---|---|
| `cui` | Cúi nhặt đồ dưới sàn |
| `ngoi_xom` | Ngồi xổm hoặc quỳ buộc dây giày |
| `ngoi_san` | Ngồi bệt xuống sàn, ngồi một lúc rồi đứng dậy |
| `nam_nghi` | **Chủ động** nằm xuống nghỉ trên nệm / ghế dài (khó nhất: tư thế y như sau khi ngã) |
| `tap` | Chống đẩy hoặc giãn cơ trên sàn |
| `sat_mep` | Đi sát mép khung hình, đi ngay dưới camera, cởi áo khoác |

**Thêm cho cả nhóm:**

- 4 đoạn **hai người**: một người ngã, người kia đi ngang qua hoặc che khuất một lúc.
- **Ít nhất 30 phút sinh hoạt bình thường** (đi lại, làm việc, không ai ngã), cắt thành đoạn 5–10 phút. Cần để
  tính số lần báo nhầm mỗi giờ; thiếu phần này thì con số đó không đáng tin.
- Đổi chỗ ngã giữa các đoạn: gần camera, giữa phòng, xa camera.

Tổng: 24 cú ngã + 24 đoạn dễ nhầm + 4 đoạn hai người + 30 phút bình thường, khoảng 2 buổi quay.

## 4. Đặt tên và ghi nhãn

Để tất cả trong `data/videos_cctv/`. Tên tệp: `<mã người>_<mã cảnh>_<số>_<ngay|dem>.mp4`, ví dụ
`n1_nga_doc_01_dem.mp4`, `n3_nam_nghi_02_ngay.mp4`, `n2_binh_thuong_01_ngay.mp4`. **Mã người đứng đầu** để script
chia theo người. Không dùng tên thật; bảng `n1` = ai giữ riêng, không đưa lên repo.

Ghi nhãn trong `data/videos_cctv/nhan.csv`, cùng định dạng với video nhóm (`docs/dap-an-video.md`):

```csv
tep,nhan,bat_dau_giay,ket_thuc_giay,ghi_chu
n1_nga_doc_01_dem.mp4,fall,12.5,31,di ra xa camera roi nga sap; nam yen toi het video
n1_nga_sau_01_ngay.mp4,fall,8,22,nga ngua; giay 22 dung day
n1_nam_nghi_01_ngay.mp4,,,,chu dong nam xuong nem
n2_binh_thuong_01_ngay.mp4,,,,10 phut di lai lam viec
```

- `fall` tính từ lúc **bắt đầu mất thăng bằng** tới lúc **đứng dậy** (hoặc hết video nếu nằm tới cuối).
  Sai một hai giây không sao.
- Đoạn dễ nhầm và đoạn bình thường: để trống `nhan`, ghi hành động vào `ghi_chu`.
- Mỗi video **phải có ít nhất một dòng** trong `nhan.csv`, kể cả video không ngã. Video không có dòng nào sẽ bị bỏ qua.

## 5. Chấm (Đạt chạy)

```powershell
.venv\Scripts\python.exe scripts\trich_khung_xuong.py cctv data\videos_cctv
.venv\Scripts\python.exe scripts\nga_su_kien.py --train gmdcsa urfall le2i cauca --test cctv
.venv\Scripts\python.exe scripts\nga_chuoi.py --train gmdcsa urfall le2i cauca --test cctv
```

Lệnh đầu trích khung xương (vài phút). Lệnh hai ra bảng theo sự cố: bắt được bao nhiêu cú ngã, báo nhầm mỗi giờ,
F1, độ trễ, khoảng tin cậy của hiệu C − A. Lệnh ba ra AUROC/AUPRC từng khung.
