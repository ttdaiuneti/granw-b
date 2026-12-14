# E1g — độ nhạy tham số (chốt 2026-11-25, trước khi chạy)

Mục đích: trả lời câu hỏi phản biện về các hằng số cố định (δ được tinh chỉnh; ε, τ, m0, k0 cố định)
và kiểm xem lợi thế GranW-B so với GranW có giữ ở mọi δ hay chỉ nhờ tinh chỉnh δ. Bổ sung, không thay
kết quả chính. Không chạy lại, không sửa file đã khóa (E1–E1f); e1_core được dùng nguyên, hằng số
được gán lại trong tiến trình (C.M0, C.K0, C.EPS, C.TAU).

## Dữ liệu và fold
17 bộ thật (nhóm A, B) qua `e1_data.all_loaders()`, cùng 5×5 fold (seed 42–46,
StratifiedKFold(5, shuffle=True)), cùng tiền xử lý và σ theo fold huấn luyện như `e1_run.run_fold`.
Nhóm C/D không chạy.

## Pipeline
P2 = GranW (tiêu chí γ_soft, bộ phân lớp có trọng số), P4 = GranW-B (γ^w, có trọng số).

## Lưới (mỗi lần đổi một tham số; còn lại giữ mặc định ε=0.001, τ=0.05, m0=5, k0=5)
- `default`: δ = δ đã chọn của fold đó cho pipeline đó (đọc từ e1_out). **Đối chứng công cụ**: reduct
  và G-mean phải trùng e1_out ở mọi block (sai số 1e-12). Lệch ở bất kỳ block nào → dừng, báo.
- `delta`: δ ∈ {0.05, 0.10, 0.15, 0.20, 0.25, 0.30}, không tinh chỉnh.
- `m0` ∈ {1, 10}; `k0` ∈ {1, 3, 10}; `eps` ∈ {0, 0.01}; `tau` ∈ {0, 0.10}: δ = δ đã chọn của fold.
  m0 ảnh hưởng γ^w và bộ phân lớp; k0 chỉ bộ phân lớp (reduct dùng lại); eps, tau ảnh hưởng tìm kiếm.

## Lưu
`e1g_out/<dataset>.csv`, một dòng/(seed, fold, method, param, value): delta, reduct, reduct_size,
accuracy, gmean, worst_recall, time_reduct_s. Runner tiếp tục được, chỉ ghi thêm.

## Phân tích (mô tả)
- Hình: G-mean trung bình 17 bộ theo δ cho GranW-B và GranW, đường ngang = kết quả đã tinh chỉnh.
- Bảng: với mỗi tham số và giá trị, G-mean và worst-class recall trung bình, |B*| trung bình, chênh
  so với mặc định; W/T/L GranW-B vs GranW và Wilcoxon hai phía (mô tả, không hiệu chỉnh), ở mỗi δ.
- Báo đúng như ra, kể cả khi nhạy.
