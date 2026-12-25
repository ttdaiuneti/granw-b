# E1l — độ nhạy của OEFRSI với các cách đọc bài gốc (CHỐT 2026-12-25, TRƯỚC khi chạy)

Lý do: phản biện độc lập R020 (F4, C2) hỏi các lựa chọn cài đặt OEFRSI mà bài gốc (Pan, Chen, Xu) không nói rõ có làm
yếu đối thủ không. E1j đã khóa (E1j_LOCK.sha256); không sửa `e1j_reducers.py`, `e1j_run.py`, `e1_config.md`.
Mã mới: `e1l_oefrsi_variants.py` (lớp con của `e1j_reducers.OEFRSI`), `e1l_run.py`. Kết quả: `e1l_out/<name>__s<seed>.csv`.

1. Dữ liệu, fold, tiền xử lý: như E1j (§15 của e1_config.md): 17 bộ thật, 5×5 fold (seed 42–46), inner 3-fold
   (seed·100+fold), `imputed()` của e1j_run (trung vị/mode + MinMax fit trên phần huấn luyện).
2. Pipeline: chỉ `OEFRSI+GranW` (so sánh chính của Bảng reducers). Tinh chỉnh chung lại từ đầu cho TỪNG cách đọc:
   lưới OEFRSI 6 cấu hình (k ∈ {0.05, 0.15, 0.30}·n × δ ∈ {0.01, 0.05}) × GranW δ_G ∈ {0.05,…,0.30}, chọn ô có tổng
   G-mean trong lớn nhất, chạy lại trên toàn bộ phần huấn luyện ngoài. Reduct rỗng → mọi thuộc tính (như E1j), trừ khi
   cách đọc nói khác.
3. Các cách đọc (mỗi cách chỉ đổi MỘT điểm so với V0):
   - V0 `literal`: đúng như E1j. Kiểm tra bắt buộc trước khi chạy: V0 phải tái tạo e1j_out (cùng cấu hình chọn, cùng
     reduct, cùng G-mean) trên ít nhất 3 block. Đã kiểm trước khi chạy (2026-12-25): 4 block (Hepatitis s42 f1,
     Congressional s43 f2, Pima s44 f3, Anneal s45 f4) trùng e1j_out ở cấu hình chọn, reduct, G-mean, độ nhạy lớp kém
     nhất, cờ reduct rỗng. Vì vậy V0 không chạy lại; phân tích dùng hàng OEFRSI+GranW của e1j_out làm V0.
   - V1 `kceil`: số láng giềng trong lớp nhỏ hơn = ceil(k/IR) thay vì round(k/IR).
   - V2 `kfloor`: max(1, floor(k/IR)).
   - V3 `zz_inf`: SD = ID/OD với 0/0 := +∞ (điểm có ID = OD = 0 không vào tập chồng lấn) thay vì 0.
   - V4 `kw1`: độ rộng nhân Gauss ở Eq. 14 tách khỏi ngưỡng dừng: exp(−d²/1) thay vì exp(−d²/δ); δ chỉ là ngưỡng dừng.
   - V5 `first_index`: vòng đầu đọc đúng chữ dòng 1 Algorithm 1 (OFI_∅ = ∞ nên mọi thuộc tính có OFI hữu hạn có SIG
     = ∞ ngang nhau): chọn thuộc tính có OFI hữu hạn có chỉ số nhỏ nhất, thay vì OFI nhỏ nhất.
   - V6 `finite_log`: r = α/β cắt vào [1e−12, 1 − 1e−12] trước khi lấy log, nên OFI luôn hữu hạn; bỏ trường hợp
     reduct rỗng do α = 0 ở mọi thuộc tính đơn (Congressional, Primary Tumor, Lymphography trong E1j).
   - V7 `nominal_ordinal`: thuộc tính định danh dùng mã số chia cho (số giá trị − 1), khoảng cách |x − y| như thuộc
     tính liên tục, thay vì 1[x ≠ y]. (Mã hóa one-hot rồi lấy Chebyshev cho đúng 1[x ≠ y], nên không phải cách đọc
     khác.)
4. Phân tích chốt trước (17 bộ, cấp dataset, G-mean và độ nhạy lớp kém nhất):
   (a) với mỗi cách đọc V: mean G-mean của OEFRSI+GranW, |B| trung bình, số reduct rỗng; Δ = P4 − V, W/T/L,
       Wilcoxon hai phía (zsplit), Holm trên 8 cách đọc (V0…V7) mỗi độ đo.
   (b) "cách đọc tốt nhất cho đối thủ" = V có mean G-mean cao nhất, chọn SAU khi có kết quả, nên chỉ báo mô tả,
       kèm Δ và p chưa hiệu chỉnh.
5. Quy tắc diễn giải chốt trước: nếu mọi cách đọc cho Δ cùng dấu với E1j và |Δ_V − Δ_V0| ≤ 0.02, viết rằng kết luận
   của Bảng reducers không phụ thuộc các cách đọc đã thử. Nếu có cách đọc làm OEFRSI ngang hoặc hơn GranW-B, báo đúng
   như vậy trong bài (mục 4.6 và phụ lục A), kèm cơ chế. Không đổi GranW-B, lưới hay cách đọc mặc định theo kết quả.
6. Chạy khi máy rảnh: nice 19, BLAS 1 luồng, song song theo (dataset, seed, cách đọc). Khóa `E1l_LOCK.sha256` khi xong.
