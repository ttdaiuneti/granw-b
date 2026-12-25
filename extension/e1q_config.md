# E1q — hai lần sinh thêm dữ liệu thiếu cho nhóm C và D (chốt trước khi có kết quả, 2026-12-25)

Lý do: cả ba phản biện độc lập (R020, R021, phiên chỉ đọc PDF) đều nêu rằng nhóm C/D chỉ dựa trên một lần sinh dữ liệu
thiếu (seed 2026). Phép kiểm chạy được trong khoảng 8 giờ máy, nên chạy thay vì chỉ nêu trong Limitations.

## 1. Thiết kế
- Seed sinh dữ liệu thiếu: 2027 và 2028 (thêm vào 2026 đã khóa). Cơ chế và tỉ lệ giữ nguyên: MCAR 20%, MAR 20% (hạng
  trung bình trên cột điều khiển, như mar_avg.py), MNAR 20%, MCAR 40%; 6 bộ của nhóm C/D; 24 điều kiện.
- Đường dẫn: `e1q_inject.patch(seed)` thay loader nhóm C (e1_data) và nhóm D (e1b_data); không sửa file đã khóa.
  Bảng đã sinh lưu ở `e1q/cache/s<seed>/`.
- Fold ngoài (seed 42–46), fold trong, lưới tham số và mã giống hệt bản đã khóa. Phương pháp ngoài không dùng bước
  min-max toàn bảng, như E1p.
- Mỗi block chạy: các pipeline COFRS/GranW (P1–P4, A1, A2, SM_random, SM_topk_soft; R.run_fold cho nhóm C,
  e1b_run.cofrs_rows cho nhóm D), tám phương pháp ngoài có tinh chỉnh (run_fair_baselines), IFROWANN (nhóm C: danh
  sách chưa tinh chỉnh của run_fold; nhóm D: như e1b_ifrowann_d.py), và Lenz et al. (e1d_lenz.run_dataset).
- Đầu ra: `e1q_out/r<seed>/<name>__s<cv>.csv`, `e1q_out/r<seed>/lenz/<name>.csv`.

## 2. Đối chứng (đã chạy trước khi khóa kế hoạch)
- `python3 e1q_inject.py`: tiêm với seed 2026 qua module này cho ra đúng 24/24 bảng đã lưu của bản khóa.
- Chạy thử seed 2026: ecoli_MAR s43 f2 (nhóm C) và oil_MNAR s44 f3 (nhóm D): 16 phương pháp/block, max|ΔG| = max|ΔW| = 0
  so với e1h/e1_out, e1b_out_full và e1p_out. Lenz ecoli_MAR (50 dòng) ΔG = 0 so với e1p_out/lenz.

## 3. Phân tích và cách trình bày (chốt trước)
- Với mỗi lần sinh r ∈ {2026, 2027, 2028}: hạng trung bình G-mean và worst-class recall của 12 phương pháp của Bảng 17
  trên 6 bộ cho mỗi cơ chế, đúng như e2b_tables.injected_table.
- Bảng 17 trong bài: hạng trung bình gộp qua ba lần sinh (trung bình của ba hạng trung bình). Phụ lục: hạng G-mean của
  GranW-B và của phương pháp tốt nhất còn lại theo từng lần sinh.
- Câu trong bài:
  - "GranW-B best / tied best under mechanism X": chỉ giữ nếu đúng ở cả ba lần sinh; nếu không, viết "best in k of 3".
  - Chênh G-mean trung bình với SVMbal: báo khoảng qua 4 cơ chế × 3 lần sinh.
  - G-mean trung bình của Gran-unw và Gran-unw-B dưới MCAR: trung bình qua ba lần sinh, kèm khoảng.
  - Số điều kiện mà Lenz et al. không bao giờ nhận đúng lớp thiểu số: khoảng qua ba lần sinh.
  - Câu hạn chế "Groups C and D rest on one realisation" được thay bằng kết quả trên ba lần sinh.
- Nhóm C/D vẫn chỉ mô tả (không kiểm định); mọi phát biểu suy luận vẫn trên 17 bộ thực.
- Hoàn chỉnh: 2 × 24 × 25 block cho mọi phương pháp, không FAILED; thiếu thì không viết bảng.
