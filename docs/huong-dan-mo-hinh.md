# Hướng dẫn đặt các tệp mô hình

Tệp `hanoi-digital-twin-models.zip` chứa các tệp trọng số mô hình **không có trên GitHub**. Chúng bị
loại khỏi git vì quá lớn (GitHub từ chối tệp trên 100 MB) và `.gitignore` bỏ qua `*.pth`.

## Trong tệp zip có gì

| Tệp trong zip | Đặt vào (tính từ thư mục gốc của repo) | Dung lượng | Dùng để làm gì |
| --- | --- | --- | --- |
| `perception/models/rfdetr_nano_traffic7_bundle/checkpoint_best_total.pth` | `perception\models\rfdetr_nano_traffic7_bundle\` | 116 MB | Bộ phát hiện RF-DETR Nano, 7 lớp (car, bus, van, others, person, motorcycle, traffic light). Đây là mô hình **mặc định** của `perception\run_rfdetr.py`. **Bắt buộc** nếu muốn chạy phát hiện và theo dõi xe. |
| `perception/models/rfdetr_nano_ua_detrac_bundle/checkpoint_best_total.pth` | `perception\models\rfdetr_nano_ua_detrac_bundle\` | 115 MB | Bộ phát hiện RF-DETR Nano bản cũ, 4 lớp (car, bus, van, others), huấn luyện trên UA-DETRAC. Tùy chọn, chỉ cần khi muốn so sánh với bản 7 lớp. |
| `policy.bin` | thư mục gốc của repo | 4,9 MB | Một policy PPO (ghi ngày 23/11/2026) nằm sẵn ở thư mục gốc. Tùy chọn: không có lệnh hay tài liệu nào trong repo dùng tới tệp này, và chưa kiểm tra nó còn chạy được với bản mô phỏng hiện tại hay không. |

Các tệp còn lại của hai thư mục `..._bundle` (`class_names.json`, `run_config.json`, `infer_image.py`, ...)
đã có sẵn trên GitHub, chỉ thiếu tệp `.pth`.

## Cách đặt

Đường dẫn trong zip trùng với đường dẫn trong repo, nên chỉ cần giải nén thẳng vào thư mục gốc của repo.

1. Clone repo, rồi chép `hanoi-digital-twin-models.zip` vào thư mục gốc (cùng chỗ với `README.md`).
2. Mở PowerShell tại thư mục gốc và chạy:

   ```powershell
   Expand-Archive -Path .\hanoi-digital-twin-models.zip -DestinationPath . -Force
   ```

   Hoặc bấm chuột phải vào tệp zip, chọn **Extract All...**, và chọn chính thư mục gốc của repo làm nơi
   giải nén (không để Windows tạo thêm thư mục con `hanoi-digital-twin-models`).

Sau khi giải nén, cây thư mục phải như sau:

```
<thư mục gốc của repo>\
├─ policy.bin
└─ perception\
   └─ models\
      ├─ rfdetr_nano_traffic7_bundle\
      │  ├─ checkpoint_best_total.pth      <- từ zip
      │  ├─ class_names.json               <- đã có trong git
      │  └─ ...
      └─ rfdetr_nano_ua_detrac_bundle\
         ├─ checkpoint_best_total.pth      <- từ zip
         └─ ...
```

Nếu muốn chép tay, đặt từng tệp đúng vào thư mục ở cột "Đặt vào" của bảng trên và **giữ nguyên tên tệp**
`checkpoint_best_total.pth` (mã nguồn tìm đúng tên này).

## Kiểm tra

```powershell
Test-Path .\perception\models\rfdetr_nano_traffic7_bundle\checkpoint_best_total.pth    # phải in ra True
Get-FileHash .\perception\models\rfdetr_nano_traffic7_bundle\checkpoint_best_total.pth -Algorithm SHA256
```

Mã SHA-256 đúng của từng tệp:

| Tệp | SHA-256 |
| --- | --- |
| `perception/models/rfdetr_nano_traffic7_bundle/checkpoint_best_total.pth` | `ac2439eec3ca6d0fb8d671ab50df8959d88655b57c05bd167a3231eaaa7e1fe8` |
| `perception/models/rfdetr_nano_ua_detrac_bundle/checkpoint_best_total.pth` | `f0833564c631a4b61acc3171596ae001d0181ec56fd8bf6cbd83c73ab8d6f47a` |
| `policy.bin` | `bfa68422d859f9d0f40dcf339e33cf1d0bc68790771f704d35a44526cc1b106a` |

Chạy thử bộ phát hiện (cần một luồng video đang chạy, xem `perception\README.md`):

```powershell
.\perception\run_rfdetr.ps1 --headless --max-frames 30
```

Muốn dùng tệp trọng số đặt ở chỗ khác thì truyền đường dẫn qua `--model`:

```powershell
.\perception\run_rfdetr.ps1 --model 'D:\models\checkpoint_best_total.pth'
```

## Các mô hình đã có sẵn trên GitHub (không cần tải thêm)

| Tệp | Là gì |
| --- | --- |
| `twin\params\ngoclam-video-clone.policy.bin` | Mạng nơ-ron lái xe học từ video Ngọc Lâm (`docs\twin.md`, mục 2c) |
| `docs\thesis-prep\results\clone-s1..s3.policy.bin` và `clone-s1..s3.round0.policy.bin` | Các policy dùng cho thí nghiệm trong đồ án |
| `twin\models\twolane\*.onnx` và `*.json` | Mạng lái ô tô và xe máy của dự án TwoLaneSim |
| `experiments\neural-behaviour\out\**\model.pt` | Mô hình của thí nghiệm neural-behaviour đã kết thúc |
