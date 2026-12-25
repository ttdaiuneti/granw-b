# E1p — chạy lại mọi phương pháp ngoài với chuẩn hóa chỉ theo fold (CHỐT 2026-12-25, TRƯỚC khi chạy)

Lý do: phản biện độc lập R020 vòng 2 (C4). `e1_run._prep` co giãn min-max mọi thuộc tính liên tục trên toàn bảng trước
khi chia fold (không dùng nhãn). Các phương pháp ngoài co giãn lại trên phần huấn luyện, nên bước này bị triệt tiêu trong
số học chính xác, trừ ba trường hợp đã đo (`r020_const_cols.py`, `r020_const_rerun.py`, `r020_global_check.py`):
(a) thuộc tính hằng trên phần huấn luyện nhưng khác trên phần đánh giá (74/4100 phép chia): MinMaxScaler dùng thang 1,
Lenz dùng khoảng 1; (b) MICE (IterativeImputer + BayesianRidge) không bất biến với thang đo, kể cả ở block không có (a);
(c) hòa khoảng cách đổi chiều ở mức sai số dấu phẩy động. Thay vì lập luận, chạy lại mọi phương pháp ngoài trên bảng
KHÔNG co giãn toàn cục (thuộc tính liên tục giữ giá trị gốc; mỗi phương pháp chỉ co giãn trên phần huấn luyện của nó).

1. Phạm vi: mọi bộ dữ liệu của bài (nhóm A–D, 41 bộ), 5 seed × 5 fold, cùng fold ngoài và fold trong như E1/E1b.
   - Tinh chỉnh (như `e1b_out`): kNN_T, SVM_T, SVM_bal_T, SMOTE_kNN_T, SMOTE_SVM_T, MICE_SMOTE_SVM_T, kNN_polar_T,
     SVM_polar_T (`e1b_baselines.run_fair_baselines`, không đổi gì khác).
   - Trên reduct B* của GranW-B (như `e1c_out`): SVM_bal_T@B4, SMOTE_SVM_T@B4, kNN_T@B4; B* đọc từ file đã khóa.
   - Chưa tinh chỉnh (như `e1_out`, nhóm A–C): kNN, SVM, SVM_bal, SMOTE_kNN, SMOTE_SVM, MICE_SMOTE_SVM, IFROWANN
     (`e1_run.run_baselines`). kNN_polar, SVM_polar chưa tinh chỉnh KHÔNG lấy từ E1p: mã hóa polar của
     `run_baselines` cần đầu vào trong [0, 1], nên trên bảng gốc nó sai; hai phương pháp này đã có bản co giãn theo
     fold ở `e1n_polar_foldwise.csv` (vòng 1) và bảng đã đọc bản đó.
   - Chưa tinh chỉnh trên reduct của GranW (như `e1_shared_check.csv`, đã khóa; dùng ở Discussion): `e1p_shared.py` →
     `e1p_out/shared/shared.csv` (bổ sung trước khi chạy, cùng ngày).
   - Lenz et al. (như `e1d_out`): LENZ_mean, LENZ_opt (`e1d_lenz.run_dataset`).
2. Bộ MAR của nhóm C dùng bản tiêm thiếu xếp hạng trung bình như trong bài (`mar_avg.patch()`, kết quả gốc ở `e1h/`);
   reduct B* của các bộ MAR đọc từ `e1h/e1_out`.
   Cách tắt co giãn toàn cục: thay `preprocess_minmax` bằng bản giữ mã hóa nhãn định danh nhưng trả giá trị gốc cho
   thuộc tính liên tục (như `r020_check_prep.py`). Không sửa file đã khóa.
3. Không chạy lại: các pipeline COFRS/GranW (P1–P4, A1, A2, đối chứng), bốn pipeline của hai bộ rút gọn đã công bố, độ
   nhạy (E1g/E1k/E1l/E1o). Lý do kiểm được: GranW dùng σ = độ lệch chuẩn trên phần huấn luyện và phép so bằng khi σ = 0,
   nên bất biến với co giãn affine; OEFRSI/SMOTE-NDERR chỉ thấy phần huấn luyện đã co giãn lại. `r020_global_check.py`
   so các pipeline này ở mọi block có (a) và một block đối chứng mỗi bộ; nếu có khác biệt, mở rộng E1p cho pipeline đó
   trước khi viết.
4. Dùng kết quả: các bảng và macro đọc E1p thay cho `e1b_out`, `e1c_out`, các phương pháp ngoài chưa tinh chỉnh trong
   `e1_out`, và `e1d_out` (lớp ghi đè trong bộ sinh bảng, như đã làm với polar ở `e1n_polar_foldwise`). File đã khóa
   giữ nguyên. Báo trong EDIT_LOG mọi số đổi. Câu giao thức trong bài viết lại: chỉ còn chuẩn hóa theo fold.
5. Chạy khi máy rảnh: nice 19, BLAS 1 luồng, song song theo (bộ, seed). Khóa `E1p_LOCK.sha256` khi xong.
