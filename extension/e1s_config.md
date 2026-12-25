# E1s — cận có fallback, độ chặt của cận và khả năng phân biệt tập con ứng viên (CHỐT 2026-12-25, TRƯỚC khi chạy)

Lý do: phản biện độc lập (phiên chỉ đọc PDF, lần 3, bản v5) nêu (M1) γ^w cho μ = 0 khi hạt rỗng còn quy tắc triển
khai dùng fallback, hỏi có đưa fallback vào tiêu chí mà vẫn giữ cận không; (M2) cận đúng nhưng cần đo độ chặt (phân
bố bound − BER), tách theo bộ và theo mức mất cân bằng, và xem cận/tiêu chí có phân biệt được các tập con ứng viên hay
chỉ tương quan với lỗi test qua các fold; tương quan 0.71 gộp fold lặp của cùng bộ. Các phép kiểm rẻ, nên chạy.

Toán (viết vào bản thảo, không phụ thuộc kết quả chạy): với μ^N tính trên lân cận hiệu dụng N(x) (hạt LOO nếu khác
rỗng, ngược lại k0 láng giềng gần nhất kèm các điểm đồng hạng), γ^w_N(B) thỏa BER(B) ≤ 2(1 − γ^w_N(B)) (cùng chứng minh
Bổ đề 2), và γ^w(B) ≤ γ^w_N(B), hiệu bằng trung bình cân bằng lớp của μ^N trên các đối tượng hạt rỗng. Đổi lại Mệnh đề 4
(barrier) không còn.

## 1. Thiết kế
- 17 bộ thực (nhóm A, B), 5 seed × 5 fold, đúng fold của e1_out. Tại mỗi block dùng δ* và B* của GranW-B (P4) đã khóa
  trong e1_out; tiền xử lý và σ đúng như e1r_run (R._prep, R._sigma trên fold huấn luyện ngoài).
- Đối chứng bắt buộc: backward_search(S, y, δ*, "w0") trả đúng B*; γ^w(B*) và BER LOO có fallback tại B* trùng cột
  gw_B_fixed, ber_fixed của e1r_out (sai khác ≤ 1e-12); G-mean test tại B* trùng giá trị khóa. Lệch thì dừng.

## 2. Đại lượng mỗi block (e1s_out/<name>__s<seed>.csv)
(i) γ^w_N(B*) = gamma_wfb; cận 2(1 − γ^w_N); kiểm BER_fb ≤ 2(1 − γ^w_N) (dung sai 1e-9); BER test cân bằng của GranW
    tại B* (1 − trung bình recall).
(ii) Kích thước lân cận fallback: với các đối tượng huấn luyện có hạt LOO rỗng và các điểm test có hạt rỗng: trung bình
    và lớn nhất của |N(x)|, tỷ lệ |N(x)| > k0.
(iii) Ứng viên trên đường tìm kiếm γ^w tại δ*: lặp lại backward_search "w0" và với MỌI tập con ứng viên B∖{a} được
    chấm ở mỗi vòng ghi (e1s_cand/<name>__s<seed>.csv): vòng, a, |B∖{a}|, γ^w, γ_soft, γ^w_N, BER LOO có fallback,
    độ chính xác cân bằng test và G-mean test của GranW trên ứng viên (σ của fold).

## 3. Trình bày (chốt trước)
- Độ chặt (từ e1r_out, cột gw_B_fixed, ber_fixed, và e1s): phân bố gap = 2(1 − γ^w(B*)) − BER_fb qua 425 fold
  (trung vị, tứ phân vị); cùng thứ đó với γ^w_N; trung bình theo bộ trong một bảng phụ lục (IR, γ^w, cận, cận với
  fallback, BER LOO, BER test, % fold có cận < 1, % hạt rỗng); tách IR ≥ 3 với IR < 3 (cùng ngưỡng Mục 4.5).
- Tương quan cận–lỗi test: thay cho hệ số gộp fold, báo trung bình các hệ số Spearman trong từng bộ (25 fold) và hệ
  số Spearman giữa 17 trung bình bộ. Lỗi test = 1 − G-mean (như Hình 3 hiện tại).
- Phân biệt ứng viên: mỗi vòng có ≥ 3 ứng viên và tiêu chí không hằng: Spearman giữa tiêu chí và độ chính xác cân
  bằng test của ứng viên; trung bình qua vòng trong block, qua block trong bộ, rồi qua 17 bộ. Báo cho γ^w và cho
  γ_soft trên cùng ứng viên; một Wilcoxon zsplit hai phía theo bộ (γ^w so với γ_soft), không Holm (phép kiểm duy nhất
  của mục này). Báo thêm cùng thứ đó với BER LOO có fallback (đại lượng trên tập huấn luyện) để biết phần nào do
  nhiễu của tập test nhỏ.
- Không chạy lại kết quả đã khóa; không đổi bảng chính. Viết theo số, không ngưỡng tự đặt.

## 4. Bổ sung sau khi xem kết quả (post hoc, chỉ mô tả; ghi 2026-12-25)
Kích thước fallback trung bình (≈195 điểm, lớn nhất ≈2530) bị thổi phồng bởi trường hợp có ít hơn k0 điểm huấn luyện
có độ tương tự dương: khi đó giá trị thứ k0 bằng 0 và mọi điểm đồng hạng, nhưng điểm có độ tương tự 0 không góp khối
lượng. e1s_fbsize.py tính, tại B* của mỗi block, cho các điểm test dùng fallback: tỷ lệ có giá trị thứ k0 bằng 0, và
số điểm có độ tương tự dương trong lân cận fallback (trung bình, lớn nhất). Chỉ dùng để mô tả câu chữ ở Định nghĩa 6.
Thêm (post hoc, mô tả): tương quan Spearman giữa gap 2(1 − γ^w) − BER_fb và tỷ lệ hạt rỗng LOO qua 17 trung bình bộ,
vì bảng theo bộ cho thấy gap lớn nhất ở Horse Colic và Sick, nơi khoảng 30% đối tượng có hạt rỗng (Mệnh đề fallback
dự báo hiệu hai cận ≤ 2e(B)).
