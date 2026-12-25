# E1s — phân tích post hoc (ghi 2026-12-25, sau khi xem kết quả E1s; chỉ mô tả, không kiểm định)
Tương quan trong bộ giữa cận và lỗi test trung bình −0.09. Để biết đó là do cận hay do lỗi test của từng fold vốn không
dự báo được từ fold huấn luyện, tính trên e1s_out (không chạy lại gì), trung bình qua 17 bộ của Spearman qua 25 fold:
(i) BER LOO có fallback (đại lượng cận chặn) với BER test cân bằng; (ii) cận 2(1 − γ^w) với BER LOO có fallback; (iii) cận với BER test cân bằng (cùng thước đo với (i)).
Số ghi vào manuscript_ai/numbers_s2.tex bằng e1s_posthoc.py.
