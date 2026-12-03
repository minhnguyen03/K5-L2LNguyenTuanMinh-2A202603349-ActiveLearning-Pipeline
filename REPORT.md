# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (`yolo26n.pt` được giữ giống nhau ở baseline và cả ba vòng train).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh, với 93 box: 80 `car`, 4 `truck`, 9 `pedestrian`. Cả 30 ảnh đều được đánh dấu đã duyệt.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: dùng `python3 tools/al.py init --seed 42`, tạo danh sách 20 ảnh phân trải đều các đoạn ghi. Danh sách được giữ nguyên sau khởi tạo; ảnh trong cùng đoạn cách nhau ít nhất 3 giây. Đây là tập khởi tạo ngẫu nhiên có kiểm soát đa dạng, không dùng nhãn test để chọn.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): không thêm quy ước ngoài [GUIDELINE.md](docs/GUIDELINE.md); áp dụng thống nhất ngưỡng 16 px, quy tắc pickup/truck/van, trường hợp che và vật cắt mép cho toàn bộ bộ test và các vòng train.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.650 | 0.765 | 0.806 | 0.785 | 0.888 | 0.239 | 0.823 |
| round0 | 20 | 0.837 | 0.897 | 0.839 | 0.867 | 0.954 | 0.713 | 0.845 |
| round1 | 35 | 0.837 | 0.853 | 0.871 | 0.862 | 0.959 | 0.787 | 0.764 |
| round2 | 50 | 0.794 | 0.848 | 0.903 | 0.875 | 0.982 | 0.565 | 0.833 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của ba lớp có nhãn trong bộ test. Kết quả đều đo trên cùng bộ test 30 ảnh đã chốt.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 45 / 11 / 0 / 6 / 6 | `d19_207.jpg` (điểm bất định 0.9203), `d19_085.jpg` (0.9202) và `d19_051.jpg` (0.9007); model đưa ra dự đoán gần ngưỡng tin cậy 0,5 hoặc nhiều dự đoán trên ảnh đông xe. |
| round2 | 15 / 15 | 36 / 8 / 0 / 2 / 2 | `d19_188.jpg` (điểm bất định 0.8452), `d19_193.jpg` (0.7158) và `d19_157.jpg` (0.6969); ảnh có nhiều vật/box che hoặc dự đoán lưng lớp làm độ chắc chắn giảm. |

Cả hai vòng đều duyệt đủ danh sách model chọn, không còn ảnh chưa duyệt. Vòng 3 chỉ có danh sách `selections/round3.txt` do vòng 2 sinh ra; chưa train hay nhập nhãn vòng 3 nên không cộng vào bảng kết quả.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): model round0 cải thiện mAP50 từ 0.650 lên 0.837 (+0.187). Round1 giữ mAP50 gần như không đổi (0.837); round2 giảm xuống 0.794 (-0.043 so với round1). Sau ba vòng, AP50 `car` tăng mạnh từ 0.888 ở baseline lên 0.982, `truck` tăng từ 0.239 lên 0.565, còn `pedestrian` tăng nhẹ từ 0.823 lên 0.833.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?: `truck` cải thiện nhiều nhất so với baseline (AP50 0.239 → 0.565 ở round2) nhưng cũng là lớp kém nhất ở round2 do chỉ có 4 box ground-truth và số mẫu nhỏ. `car` là lớp mạnh nhất (AP50 0.982). `pedestrian` dao động và giảm ở round1/round2; chỉ có 9 box ground-truth nên một vài lỗi có thể làm AP50 biến động lớn.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi): ví dụ bỏ sót `d19_042.jpg` (round2) với hai xe nhỏ và một pedestrian ở mép/độ xa: các box ground-truth không được model phát hiện hết, có thể do vật nhỏ, khoảng cách xa và hậu cảnh. Ví dụ nhận nhầm `d19_024.jpg`: dự đoán `car` conf 0.5717 tại x≈115–145 được đánh giá là FP; vị trí này gần/chiếm vùng xe truck nên model có thể đã nhầm phần xe hoặc tạo box trùng sai lớp.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?: vòng 0 được seed ngẫu nhiên, trải đều các đoạn ghi và ưu tiên che phủ; các vòng sau chỉ chọn tối đa 15 ảnh có điểm bất định cao dựa trên dự đoán của model. Do vậy, ảnh active learning tập trung vào cảnh model phân vân như nhiều xe gần nhau hoặc box có độ tin cậy gần 0,5, thay vì trải đều ngẫu nhiên. Một số ảnh có thể được chọn dù không có box gợi ý và vẫn cần kiểm thủ công.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Bộ test chỉ có 30 ảnh, chỉ 93 box; số lượng test truck/pedestrian rất nhỏ. Hơn nữa dữ liệu lấy từ ba đoạn ghi nên kết quả chủ yếu phản ánh điều kiện và phân phối đoạn ghi này, không chứng minh model tổng quát cho thời tiết, góc quay, độ phân giải hoặc địa điểm khác. Một ít FP/FN có thể làm mAP và AP từng lớp thay đổi đáng kể.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng sau round2 vì đã hoàn thành hai vòng active learning quy định: thêm 15 ảnh ở round1 và 15 ảnh ở round2, tổng 50 ảnh train. Với hai giờ thêm, tôi sẽ chạy một vòng round3 bằng danh sách đã sinh ra, rút kinh nghiệm từ round1/2 để rà kỹ các vật nhỏ/che khuất, chỉnh lại nhãn train nếu phát hiện sai nhất quán, rồi huấn luyện và đánh giá trên bộ test cố định để xem round3 có cải thiện hay không. Không thay đổi hoặc huấn luyện trực tiếp trên bộ test.
