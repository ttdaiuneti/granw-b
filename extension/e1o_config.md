# E1o — ba phép thử thêm cho OEFRSI (CHỐT 2026-12-25, TRƯỚC khi chạy)

Lý do: phản biện độc lập R020 vòng 2 (F4, F5, C2) hỏi (i) cơ số logarit, vì luật dừng so SIG với ngưỡng tuyệt đối δ
nên đổi cơ số không chỉ là đổi đơn vị; (ii) thứ tự dòng khi hòa khoảng cách láng giềng; (iii) cách đọc V7 (mã định danh
như số) phụ thuộc thứ tự mã, vốn tùy ý. E1j và E1l đã khóa; không sửa `e1j_reducers.py`, `e1j_run.py`, `e1l_*`.
Mã mới: `e1o_run.py`. Kết quả: `e1o_out/`.

Dữ liệu, fold, tiền xử lý, `imputed()`, bộ phân lớp GranW, lưới: như E1j/E1l (17 bộ thật, 5×5 fold seed 42–46, inner
3-fold seed·100+fold, lưới OEFRSI 6 cấu hình × δ_G 6 giá trị). Reduct rỗng → mọi thuộc tính, như E1j.

1. V8 `log2` (cách đọc thứ tám, cùng loại với E1l): logarit cơ số 2 ở Eqs. 18–19, tức OFI và SIG chia cho ln 2; độ rộng
   nhân (Eq. 14) và ngưỡng dừng δ giữ như V0. Tinh chỉnh chung lại từ đầu như E1l. 17 bộ × 25 block.
   Phân tích: thêm một hàng vào Bảng A2 (G-mean, |B|, số reduct rỗng, Δ = P4 − V8, W/T/L, Wilcoxon zsplit). Holm tính
   trên cả chín cách đọc (V0…V8) cho mỗi độ đo.
2. P-row `rowperm`: thứ tự dòng. Với V0 và cấu hình (k, δ, δ_G) mà E1j đã chọn cho từng block (đọc từ `e1j_out`, không
   tinh chỉnh lại, để chỉ đổi đúng một thứ là thứ tự dòng), hoán vị các dòng của phần huấn luyện ngoài bằng 3 hoán vị
   (numpy default_rng(10000·seed + 100·fold + r), r = 1, 2, 3), chạy lại OEFRSI, đánh giá GranW trên fold kiểm tra.
   Đối chứng bắt buộc trước khi chạy: hoán vị đồng nhất phải cho lại đúng reduct và G-mean của `e1j_out` ở ≥ 3 block.
   Phân tích: tỉ lệ (block, hoán vị) có reduct trùng V0; với mỗi r, mean G-mean cấp dataset và Δ = P4 − OEFRSI;
   khoảng [min, max] của Δ trên 3 hoán vị.
   Quy tắc diễn giải: nếu |Δ_r − Δ_V0| ≤ 0.01 với cả 3 hoán vị, viết rằng thứ tự dòng không đổi kết luận; nếu không,
   báo đúng khoảng Δ.
3. P-code `codeperm`: thứ tự mã của V7. Với V7 và cấu hình mà E1l đã chọn cho từng block (đọc từ
   `e1l_out/*__nominal_ordinal.csv`), hoán vị ngẫu nhiên các giá trị mã của từng thuộc tính định danh trên phần huấn
   luyện (3 hoán vị, default_rng(20000·seed + 100·fold + r)), rồi chia cho (max − min) như V7, chạy lại OEFRSI, đánh giá
   GranW (GranW không dùng mã định danh như số nên không đổi). Đối chứng: hoán vị đồng nhất cho lại đúng `e1l_out` ở ≥ 3
   block. Phân tích như mục 2.
   Diễn giải: V7 được gọi là phép thử áp lực (ordinal stress test), không phải một độ đo hợp lệ cho thuộc tính định danh.
   Báo khoảng Δ trên 3 hoán vị mã cùng với Δ của V7.
4. Không đổi GranW-B, lưới hay cách đọc mặc định theo kết quả.
5. Chạy khi máy rảnh: nice 19, BLAS 1 luồng, song song theo (dataset, seed, phép thử). Khóa `E1o_LOCK.sha256` khi xong.
