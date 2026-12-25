# E1k config (tach khoi e1g_config.md 2026-12-24 de giu khoa E1g; noi dung chot truoc khi chay, khong doi)

## E1k — đổi đồng thời bốn hằng số (chốt 2026-12-24, trước khi chạy)
Lý do: Limitations ghi "ε, τ, m0, k0 varied one at a time only; joint effect not studied" — câu tự nhận cho một phép
kiểm rẻ. Bổ sung hai góc của lưới E1g, đổi cả bốn hằng số cùng lúc, δ = δ đã chọn của fold:
- `joint_low`: ε = 0, τ = 0, m0 = 1, k0 = 1; `joint_high`: ε = 0.01, τ = 0.10, m0 = 10, k0 = 10.
Cùng 17 bộ, 5×5 fold, P2 và P4, cùng đối chứng tái lập `default` (dừng nếu lệch). Dùng nguyên `e1g_sens.run_fold`
với GRID thay bằng hai góc (đặt mọi hằng số cùng lúc). Ghi `e1k_out/<name>.csv`; khóa `E1k_LOCK.sha256`.
Phân tích (mô tả, như E1g): G-mean, worst-class recall, |B*| trung bình mỗi góc; chênh so với mặc định; W/T/L và
Wilcoxon GranW-B vs GranW ở mỗi góc. Báo đúng như ra.
