# E1r — leave-one-out với thang đo tính lại, và hạt rỗng (CHỐT 2026-12-25, TRƯỚC khi chạy)

Lý do: phản biện độc lập (phiên chỉ đọc PDF, lần 2) nêu (M1) γ^w và cận dùng σ_a tính trên cả U, kể cả x; (M2) γ^w
cho μ = 0 khi hạt rỗng còn GranW dùng k0 láng giềng, mà fallback chiếm 11.0% dự đoán test của GranW-B. Hai phép kiểm
rẻ (không tinh chỉnh δ lại) nên chạy thay vì nêu hạn chế.

## 1. Thiết kế
- 17 bộ thực (nhóm A, B), 5 seed × 5 fold, đúng fold của e1_out. Tại mỗi block dùng δ* và reduct B* của GranW-B (P4)
  đã khóa trong e1_out; tiền xử lý đúng như e1_run.run_fold (R._prep, σ = std ddof=1 trên giá trị quan sát của fold
  huấn luyện ngoài, 1.0 khi < 2 giá trị).
- Leave-one-out chặt: với mỗi x của tập huấn luyện ngoài U và mỗi thuộc tính liên tục a, σ_a^{(-x)} là std (ddof=1)
  của các giá trị quan sát trên U∖{x} (bằng σ_a khi x_a thiếu; 1.0 khi còn < 2 giá trị). Hàng x của ma trận tương tự
  dùng σ^{(-x)}: S^strict_a[x, y] = s_a(x, y; σ_a^{(-x)}). Cột/hàng khác không đổi vai trò vì khối lượng LOO tại x chỉ
  dùng hàng x. Định lý 1 áp dụng nguyên văn cho cặp (γ^w_strict, BER_strict).
- Đối chứng bắt buộc: backward_search(S, y, δ*, "w0") với S cố định phải trả đúng B* đã khóa ở MỌI block; với σ^{(-x)}
  thay bằng σ thì S^strict phải trùng S. Lệch thì dừng và tìm nguyên nhân.

## 2. Đại lượng mỗi block
(i) B_strict = backward_search(S^strict, y, δ*, "w0"); cùng hay khác B*; |B_strict|.
(ii) G-mean, worst-class recall test của GranW trên B_strict (granule_predict, σ của fold huấn luyện như khi triển khai).
(iii) γ^w(B*) và γ^w(A) dưới S và S^strict; BER LOO của quy tắc triển khai (có fallback) dưới S và S^strict tại B*;
     kiểm cận BER ≤ 2(1 − γ^w) dưới S^strict (dung sai như e1_out).
(iv) Hạt rỗng tại B*, S cố định: tỷ lệ đối tượng huấn luyện có hạt LOO rỗng (chung và trong lớp nhỏ nhất); tỷ lệ đúng
     của dự đoán LOO dùng fallback; BER LOO khi tính mọi đối tượng hạt rỗng là sai (quy tắc không fallback);
     tỷ lệ dự đoán test dùng fallback và tỷ lệ đúng của chúng.

## 3. Trình bày (chốt trước)
- Báo: % block có B_strict = B*; trung bình |γ^w_strict − γ^w| tại B*; chênh G-mean và worst recall (B_strict − B*)
  trung bình qua 17 bộ, W/T/L theo bộ, một kiểm định Wilcoxon zsplit hai phía (không Holm, phép kiểm duy nhất);
  số block cận dưới S^strict bị vi phạm (kỳ vọng 0).
- Hạt rỗng: các tỷ lệ ở (iv) trung bình qua 17 bộ (và khoảng giữa các bộ); BER LOO có fallback, không fallback, và
  cận 2(1 − γ^w), trung bình qua bộ.
- Văn bản: thêm nhận xét toán (cận giữ nguyên với σ tính lại không có x) + một đoạn ngắn ở Mục 4.3 chẩn đoán; bỏ câu
  hạn chế "a leave-one-out that also recomputes the scales σ_a is not covered". Viết theo số, không ngưỡng tự đặt.
- Không chạy lại bất kỳ kết quả đã khóa nào; không đổi bảng chính.
