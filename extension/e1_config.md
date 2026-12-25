# E1 — lưới cấu hình — 2026-10-03

**Đã duyệt (user, 2026-10-03):** baseline ngoài chạy trên TOÀN BỘ thuộc tính; bổ sung D-B và D-C; có MICE+SMOTE+SVM. D-B/D-C còn chờ xác minh từng bộ.

Nguyên tắc: chốt toàn bộ lưới trước khi chạy; runner append-only, resume theo
(dataset, seed, fold, pipeline); khoá từng dataset khi chạy xong; chỉ được THÊM dataset sau.
Kết quả ghi `extension/e1_raw_results.csv` (không đụng `raw_results.csv` đã khoá).

## 1. Dữ liệu
- **D-A (15 bộ hiện có):** giữ nguyên loader/tiền xử lý của PP2.
- **D-B (thiếu tự nhiên + IR cao) — đã xác minh trên OpenML 2026-10-03:**
  `sick` (OpenML 38; 3772×29, IR 15.3, 5.4% ô thiếu) và `anneal` (OpenML 2; 898×38,
  K=5, IR 85.5, 63.3% ô thiếu — bộ ĐA LỚP duy nhất, kiểm phần multiclass). Loại: ozone,
  thyroid-allbp/ann, pc1, kc1 (bản OpenML không còn missing); breast-cancer, eucalyptus
  (IR<3); arrhythmia (m=279); ipums (n lớn); cervical cancer không có trên OpenML (chưa
  tra UCI — tuỳ chọn thêm sau). **Lưu ý:** `sick` cùng họ dữ liệu tuyến giáp Garvan với
  Hypothyroid → có thể không độc lập; nêu trong bài + LODO.
- **D-C (benchmark imbalanced-learn 0.12.4, Lemaître et al., đầy đủ → tiêm thiếu):**
  ecoli (336×7, IR 8.6), yeast_me2 (1484×8, 28.1), solar_flare_m0 (1389×32, 19.4),
  oil (937×49, 21.9), car_eval_4 (1728×21, 25.6), libras_move (360×90, 14.0). Loại:
  thyroid_sick/sick_euthyroid (trùng họ thyroid), abalone/wine_quality (n lớn),
  arrhythmia/us_crime/spectrometer (m≥90 và n lớn).
  Tiêm thiếu 20% ô theo hai cơ chế: MCAR; MAR (xác suất thiếu của thuộc tính j tăng theo
  hạng của một thuộc tính khác luôn quan sát được). Tiêm MỘT lần trước khi chia fold,
  seed cố định, lưu bản đã tiêm → 12 biến thể.
- **Phân tích chính:** 17 bộ thiếu tự nhiên (D-A + D-B). **Phụ:** 12 biến thể D-C theo
  cơ chế thiếu. Không gộp hai nhóm vào một Friedman.

## 2. Pipeline (reduct × classifier) — tất cả dùng chung m0=5, k0=5, ε=0.001, τ=0.05
| Mã | Tiêu chí reduct | Bộ phân lớp |
|---|---|---|
| P1 | γ_soft | Gran-unw |
| P2 | γ_soft | GranW (= bài hiện tại) |
| P3 | γ^w_0 | Gran-unw |
| **P4** | **γ^w_0** | **GranW (đề xuất)** |
| A1 | γ^w (có fallback) | GranW — ablation suy biến |
| A2 | γ^w_self | GranW — ablation self-term |

## 3. Baseline ngoài (không qua reduct COFRS, trên toàn bộ thuộc tính)
SVM_bal, kNN, IFROWANN (faithful), kNN_polar, SVM_polar, median+SMOTE+kNN,
median+SMOTE+SVM, MICE+SMOTE+SVM. (Chốt: chạy trên TOÀN BỘ thuộc tính.)

## 4. Giao thức
- CV lặp 5×5 (seed 42–46), StratifiedKFold.
- δ tune RIÊNG cho từng pipeline: inner 3-fold trên train, lưới {0.05,…,0.30}, tối đa
  G-mean của chính pipeline đó.
- Size-matched control cho P4: random-k (30 lần) và top-k theo thứ tự loại của γ_soft, k=|B*|.
- Đánh giá reduct bằng `research-commons/eval_harness/protocol.py` (acc_3nn, acc_svm_rbf)
  — copy version vào repo, ghi registry.

## 5. Ghi theo fold
dataset, seed, fold, pipeline, delta, reduct (JSON), |B*|, accuracy, G-mean, worst-recall,
macro-F1, time_reduct_sec, time_eval_sec, γ^w(A), γ^w(B*), BER_LOO(B*), cờ cận (Thm 2,
Cor search guarantee), acc_3nn, acc_svm_rbf.

## 6. Thống kê
Friedman + Holm-Wilcoxon (P4 làm control), CD diagram, LODO, Spearman(gain P4−P2, IR);
báo tỉ lệ fold có cận thông tin.

## 7. Cài đặt bắt buộc (từ soát E0)
R lưu dạng tổng chưa chuẩn hoá, so với δ|A| có dung sai; cập nhật trừ S_a (O(m²n²));
fallback dùng argpartition; kiểm reduct trùng bản dựng-lại-từ-đầu trên vài fold.

## 8. Ước lượng chi phí
Hypothyroid ~10 s/reduct hiện tại; tune δ 6×3 + outer 25 × 6 pipeline → vài giờ cho bộ lớn
nhất, toàn bộ D-A ước 6–10 giờ (chạy nền, resume được). D-B/D-C tuỳ n.

## 9. Quyết định cài đặt khi build (2026-10-03, trước khi chạy đầy đủ)
- Gate tái lập `e1_gate_reproduce.py`: PASS — reduct γ_soft/γ^w_0 trùng 75/75 fold với code
  cũ; 16 795/16 795 dự đoán không-hoà trùng bộ phân lớp cũ.
- Hoà: khối lượng bằng nhau (tương đối 1e-12) → lớp chỉ số nhỏ nhất; fallback k0 lấy cả
  các điểm đồng hạng tại giá trị thứ k0 (không phụ thuộc thứ tự sort). ~13% dự đoán ở D-A
  rơi vào fallback/hoà → số E1 của P2 KHÁC `raw_results.csv` đã khoá ở các điểm đó; bản
  thảo phải cập nhật Definition neighbourhood.
- Đo thử: Sick 220 s/fold, RSS 4.9 GB; chạy 6 worker.
- Thống kê cố định trong `e1_stats.py` (viết trước khi xem kết quả đầy đủ).

## 10. E1b — bổ sung theo review_v2_round1.md (CHỐT 2026-10-04, TRƯỚC khi chạy)
COFRS rows của E1 giữ nguyên (đã khoá). E1b ghi vào `e1b_out/` (không ghi đè e1_out).
1. **Baseline công bằng (E-2, E-6)** trên cả 29 điều kiện, cùng 25 fold ngoài:
   - Thuộc tính định danh: điền mode + one-hot (fit trên train, handle_unknown='ignore');
     liên tục: median + MinMax (fit trên train). MICE: IterativeImputer(max_iter=10) cho
     liên tục, điều kiện trên one-hot của định danh (định danh điền mode).
   - SMOTE-NC khi có cả liên tục và định danh; SMOTEN khi toàn định danh; SMOTE khi toàn
     liên tục; k = min(5, n_min−1); oversampling CHỈ trên train (cả inner lẫn outer).
   - Ngân sách tune = 6 cấu hình / mô hình (bằng δ của COFRS), inner 3-fold cùng seed
     (seed·100+fold), tối đa G-mean: SVM-họ: (C, γ) ∈ {0.1, 1, 10} × {scale, 0.1}; kNN-họ:
     k ∈ {1, 3, 5, 7, 9, 11}.
   - Polar: chuẩn hoá MinMax theo fold (fit train) trước khi encode.
   - IFROWANN giữ nguyên (similarity chuẩn hoá theo range của train → bất biến affine).
2. **Đối chứng tiêu chí ở cùng ngưỡng (E-1):** GranW với reduct tìm bằng γ_soft tại δ*
   của GranW-B (`P2atP4delta`); cộng thống kê dừng-tại-rào và γ^w(B*) ≥ γ^w(A).
3. **S-1:** 6 bộ nhóm C × {MNAR 20%, MCAR 40%} = 12 điều kiện mới, chạy ĐỦ pipeline E1
   (COFRS + baseline công bằng). MNAR: ô (i,j) thiếu với xác suất 2·rate·r_ij, r_ij = hạng
   của chính giá trị x_ij trong cột j chia n (giá trị lớn dễ thiếu hơn), mọi cột. Seed 2026.
4. **Thống kê thay "parity" (E-2):** biên tương đương ±0.02 G-mean và ±0.02 worst-recall
   (chốt trước; bằng cỡ hiệu ứng P4−P2), TOST hai phía trên chênh lệch cấp dataset bằng
   Wilcoxon một phía ở mỗi biên (α=0.05); kèm trung vị Hodges–Lehmann và KTC 95%.
5. **T-2:** "có thông tin" = cận 2(1−γ^w) < 1−1/K (tốt hơn đoán hằng); báo cả tỉ lệ < 1;
   Spearman cấp fold giữa cận và 1−G-mean test.
6. **E-7:** probe chung bổ sung balanced accuracy (cùng bộ phân lớp/fold của protocol v1).
7. **T-6:** đếm số điểm test có R_CO=0 với mọi điểm train (fallback khối lượng 0) và kích
   thước tập fallback; quy tắc giữ nguyên (lớp chỉ số nhỏ nhất), nêu tường minh.

## 11. E1c — tách nguồn chênh lệch với baseline mạnh (CHỐT 2026-10-04, TRƯỚC khi chạy)
Bối cảnh: E1b cho GranW-B thấp hơn SVM_bal_T 0.016 G-mean (n.s.) trên 17 bộ thực. GranW-B dùng
B* (~25% thuộc tính), baseline dùng toàn bộ. Câu hỏi: chênh lệch đến từ số thuộc tính hay bộ phân lớp.
1. Với mỗi điều kiện (41) và khối (seed, fold), lấy reduct B4 của P4 (e1_out / e1b_out_full, đã khoá).
   Chạy lại đúng các baseline E1b (cùng Prep, cùng lưới 6 cấu hình, cùng inner 3-fold seed·100+fold)
   CHỈ trên cột B4: `SVM_bal_T@B4`, `SMOTE_SVM_T@B4`, `kNN_T@B4`. Không thêm mô hình/cấu hình nào khác.
   MICE không chạy (chi phí; ghi rõ là giới hạn).
2. Ghi `e1c_out/<name>.csv`, cùng cột như e1b_out; khoá bằng checksum khi xong.
3. Phân tích chốt trước (17 bộ thực = chính; nhóm C/D báo phụ), G-mean và worst-recall cấp dataset:
   (a) SVM_bal_T@B4 vs SVM_bal_T — chi phí của việc chỉ dùng B4;
   (b) P4 vs SVM_bal_T@B4 — khác biệt bộ phân lớp khi cùng thuộc tính;
   (c) SMOTE_SVM_T@B4 vs SMOTE_SVM_T, kNN_T@B4 vs kNN_T — phụ.
   Báo Δ, W/T/L, Wilcoxon hai phía, Holm trong mỗi họ {(a),(b),(c1),(c2)}, HL + KTC 95%, TOST ±0.02.
4. Quy tắc diễn giải chốt trước: (a) TOST đạt → B4 giữ được thông tin cho SVM, chênh lệch là do bộ
   phân lớp; (a) thấp hơn có ý nghĩa → chênh lệch chủ yếu do số thuộc tính. Không đổi cấu hình
   GranW-B hay baseline dựa trên kết quả E1c.

## 12. E1d — baseline Lenz et al. (2021), cài đặt trung thành (CHỐT 2026-10-04, TRƯỚC khi chạy)
Nguồn: Lenz, Peralta, Cornelis, IJCRS 2021, LNCS 12872:192–200 (bản Ghent biblio 8725636.pdf, đã đọc đủ).
Lý do: phản biện vòng 2 (R-1) — bài là bộ phân lớp tập thô mờ cho dữ liệu thiếu gần nhất, có đủ mô tả để cài.
1. Quan hệ theo thuộc tính: số R_i(y,x) = 1 − |y_i − x_i|/r_i (r_i = miền giá trị trên train, cắt về [0,1]);
   định danh (bài gốc không nêu; lựa chọn của chúng tôi, ghi rõ): R_i = 1[y_i = x_i].
   Thiếu: R_i^max = 1 (lạc quan), R_i^min = 0 (bi quan). Kết hợp f = trung bình trên m thuộc tính.
2. FRNN-OWA, chỉ xấp xỉ trên (như bài gốc): C(y) = Σ_j w_j · (giá trị R(y,x) lớn thứ j trên x ∈ C),
   trọng số tuyến tính giảm w_j ∝ (k − j + 1), k = min(20, |C|). Điểm lớp = (1−λ)·C^min + λ·C^max; dự đoán = argmax
   (hoà → lớp chỉ số nhỏ nhất).
3. Hai biến thể: `LENZ_mean` (λ = 0.5, chiến lược "Mean") và `LENZ_opt` (λ tối ưu trên train bằng leave-one-out,
   bỏ chính điểm khỏi lân cận, cực đại AUROC — Hand–Till khi K>2; thay Malherbe–Powell 20 lần đánh giá bằng lưới
   21 giá trị λ ∈ {0, 0.05, …, 1}, cùng ngân sách). Toàn bộ thuộc tính, không điền khuyết, không tinh chỉnh gì khác.
4. Chạy cả 41 điều kiện, cùng 25 khối; ghi `e1d_out/<name>.csv` (cột như e1b_out); khoá bằng checksum.
5. Phân tích: `LENZ_opt` vào họ so sánh chính của Bảng stats (họ Holm tăng từ 10 lên 11 so sánh, áp cho mọi dòng);
   `LENZ_mean` báo phụ. Không thay đổi GranW-B hay baseline khác theo kết quả E1d.

## 13. E1e — tiêu chí lỗi cân bằng bỏ một trực tiếp (CHỐT 2026-10-04, TRƯỚC khi chạy)
Lý do: góp ý phản biện ngoài (user chuyển, 2026-10-04), mục 18: "γ^w có tốt hơn việc tối ưu trực tiếp
1 − BER_LOO của chính GranW không?" — phép thử có thể bác bỏ đóng góp chính; bài đang ghi là hướng tương lai.
1. Hai tiêu chí mới, cùng hạt bỏ một, cùng trọng số w_k^{-x} = 1/max(|D_k^{-x}|, m0), cùng quy tắc đồng hạng
   (lớp chỉ số nhỏ nhất, REL_TIE) như γ^w_0 (`e1_core._masses`):
   - `ber0` (pipeline **P5**, phép thử chính): Q(B) = 1 − BER_LOO(B), dự đoán bỏ một = argmax khối lượng có trọng
     số trong hạt bỏ một; hạt rỗng ⇒ dự đoán sai (đối ứng chính xác của γ^w_0: hạt rỗng ⇒ μ = 0).
   - `berfb` (pipeline **P5fb**, phụ): như trên nhưng hạt rỗng dùng dự phòng k0 (đúng luật GranW khi triển khai;
     đại lượng `ber_loo` trong diagnostics).
2. Mọi thứ khác giữ nguyên E1: cùng 17 bộ thực (nhóm A+B), 5×5 CV cùng seed, cùng lưới δ ∈ {0.05,…,0.30} tinh
   chỉnh bằng 3-fold trong (seed·100+fold) cực đại G-mean trong, cùng tìm kiếm lùi (ε = 0.001, τ = 0.05), bộ phân
   lớp GranW (có trọng số) trên B*. Nhóm C/D không chạy (chỉ mô tả; ngoài phạm vi câu hỏi).
3. Ghi `e1e_out/<name>.csv` (cột như e1_out; diagnostics tính như E1); khoá bằng checksum `E1e_LOCK.sha256`.
4. Phân tích chốt trước (17 bộ thực, cấp dataset, G-mean và độ nhạy lớp kém nhất): P5 − P4 và P5fb − P4:
   Δ, W/T/L, Wilcoxon hai phía (zsplit), Holm trên 2 so sánh trong mỗi độ đo, HL + KTC 95%, TOST ±0.02.
   Phụ: |B*|, thời gian rút gọn, P5 − P2.
5. Quy tắc diễn giải chốt trước:
   (a) không khác biệt / tương đương → tối ưu trực tiếp lỗi cân bằng không hơn γ^w; γ^w giữ ưu thế là đại lượng
       liên tục có cận chứng minh — giữ nguyên đóng góp, báo kết quả.
   (b) P5 (hoặc P5fb) hơn P4 có ý nghĩa (Holm < 0.05) → báo trung thực; sửa phần đóng góp: γ^w là đại lượng thay
       thế có cận, không phải tiêu chí tốt nhất về thực nghiệm.
   (c) P4 hơn có ý nghĩa → bằng chứng cho tính mềm của γ^w.
   Không thay đổi GranW-B, P1–P4 hay baseline dựa trên kết quả E1e.

## 14. E1f — giao thức đánh giá chung với tiền xử lý trong fold (CHỐT 2026-10-04, TRƯỚC khi chạy)
Lý do: góp ý phản biện ngoài, mục 17: Bảng B3 (e1_harness) điền khuyết + min-max trên TOÀN BỘ dữ liệu (quy ước
probe chung, không dùng nhãn). Chạy lại cùng 3-NN và SVM-RBF mặc định, cùng tập rút gọn đã lưu (cột `reduct`
của P2, P4 trong e1_out; ALL = mọi thuộc tính), cùng 25 khối, nhưng điền trung vị/mode và min-max FIT trên fold
huấn luyện. Ghi `e1f_harness_infold.csv`. Báo cả hai phiên bản; diễn giải chính dựa trên bản trong fold.

## 15. E1j — bộ rút gọn đã công bố có xử lý mất cân bằng (CHỐT 2026-12-24, TRƯỚC khi chạy)
Lý do: bài đề xuất một tiêu chí rút gọn nhưng chưa so với bộ rút gọn đã công bố nào có xử lý mất cân bằng. Li & Guo 2023 không cài đúng bài gốc được (Eq. 3 không nói gộp
khoảng cách nhiều thuộc tính thế nào; tập biên theo từng đối tượng, μ ở Eq. 10, f ở Eq. 11 không định nghĩa; không có
mã; đã xem ảnh trang 4–6). Người dùng chọn (2026-12-24): Pan, Chen, Xu (FSS 2025/2026, OEFRSI, L450) và Zhang et al.
(GrC 2018, SMOTE-NDERR, L102). Không sửa file đã khóa; ghi `e1j_out/<name>.csv`, khóa `E1j_LOCK.sha256` khi xong.
1. Dữ liệu và fold: 17 bộ thật (nhóm A, B), cùng 5×5 fold (seed 42–46), cùng inner 3-fold (seed·100+fold) như E1.
   Nhóm C/D không chạy.
2. Đầu vào của hai bộ rút gọn (cả hai bài gốc dùng dữ liệu đầy đủ): `e1b_baselines.Prep(impute="simple")` fit trên
   phần huấn luyện (trung vị/mode, MinMax). Rút gọn ở mức THUỘC TÍNH GỐC để so được với |B*| của GranW-B: khoảng cách
   theo thuộc tính d_a = |x_a − y_a| (liên tục, đã MinMax, cắt [0,1]) hoặc 1[x_a ≠ y_a] (định danh) — lựa chọn của
   chúng tôi cho thuộc tính định danh, bài gốc không nêu.
3. OEFRSI (Pan et al., Definitions 1–11, Algorithm 1; công thức đối chiếu ảnh trang 6–9):
   - R_A = 1 − d_A, d_A = Chebyshev (max theo thuộc tính) như Eq. 16. K_A(x) = k điểm gần nhất, gồm chính x (quan hệ
     phản xạ, Eq. 1–2). IOverlap = ∪_i (upper kNN(D_i) − D_i) = các x có điểm khác lớp trong K_A(x).
   - hit/miss (Def. 1): k láng giềng gần nhất trong lớp của x (không tính x) và trong lớp D_j; tìm trong lớp nhỏ hơn
     của cặp (D_i, D_j) dùng max(1, round(k/IR_ij)) (Def. 2 lời bình, Eq. 14 lời bình); cắt theo cỡ lớp.
     OD, ID theo Eq. 11 với k là số láng giềng miss đã dùng; giới hạn khi tập rỗng: min(∅) = +∞, nên MOH rỗng ⇒ OD = 0,
     MIH rỗng ⇒ ID = +∞; SD = ID/OD theo Eq. 12 với 0/0 := 0 (mọi miss trong vùng hit là chồng lấn tối đa); SD(x) = min_j
     (Eq. 13); Overlap = {x ∈ IOverlap : SD(x) ≤ 1}. Lớp thiểu số: |D_i| < n/q (§3.1). Cặp chồng lấn theo Def. 4.
   - Sim theo Eq. 14, ε^x_y theo Eq. 15, xấp xỉ theo Eq. 16, OFI theo Eq. 18–19 với log tự nhiên (bài không nêu cơ số);
     |·| của tập mờ = tổng độ thuộc. α/β ∈ {0, 1} cho OFI = +∞ (đúng công thức).
   - Algorithm 1: thêm thuộc tính có SIG = OFI_red − OFI_{red∪a} lớn nhất nếu SIG > δ, dừng khi không còn. Vòng đầu
     (OFI_∅ = ∞ ở dòng 1 làm SIG vô hạn với mọi a) chọn a có OFI_{a} nhỏ nhất — cách đọc của chúng tôi; dòng 11
     "TR = TR ∪ a_i" đọc là tr = red ∪ {a_i} của ứng viên tốt nhất.
   - δ ở Eq. 14 (độ rộng nhân Gauss) cùng ký hiệu với δ dừng ở Algorithm 1; đọc đúng chữ: cùng một δ, nên δ = 0 của lưới
     gốc bị loại (chia cho 0). Lưới 6 cấu hình (cùng ngân sách với các phương pháp khác): k ∈ {0.05, 0.15, 0.30}·n ×
     δ ∈ {0.01, 0.05}, phủ hai đầu lưới của bài gốc (k từ 0.05n đến 0.3n; δ từ 0 đến 0.05).
4. SMOTE-NDERR (Zhang et al., Eq. 6–9, Algorithm 1–2; đối chiếu ảnh trang): SMOTE trên phần huấn luyện bằng
   `e1b_baselines._smote` (SMOTE/SMOTENC/SMOTEN, k = min(5, n_min − 1), mọi lớp không phải đa số lên bằng lớp đa số,
   random_state = seed), rồi khoảng cách Euclid trên các d_a của tập con; bán kính theo điểm Eq. 6, lân cận không gồm
   chính điểm (Eq. 7), NEC = đa số trong lân cận (hòa → lớp chỉ số nhỏ nhất), NDER = tỉ lệ sai kiểu bỏ một (Eq. 8).
   Algorithm 2: A = argmin NDER_{a}, rồi thêm argmin NDER_{A∪a} cho đến khi NDER_A ≤ NDER_AT. Lưới bán kính 6 giá trị
   δ ∈ {0.05, 0.10, …, 0.30} (bài gốc 0.03–0.30).
5. Bộ phân lớp trên tập con (mỗi bộ rút gọn × hai bộ phân lớp = 4 pipeline):
   - `OEFRSI+GranW`, `NDERR+GranW`: bộ phân lớp GranW (e1_core.granule_predict, có trọng số) với δ_G ∈ {0.05,…,0.30}.
     Đây là so sánh chính: cùng bộ phân lớp với GranW-B (P4), chỉ khác tiêu chí rút gọn.
   - `OEFRSI+SVMbal`, `NDERR+SVMbal`: SVM_bal_T (cùng Prep, cùng lưới 6 cấu hình SVM như E1b) trên tập con.
   Tinh chỉnh chung trong inner 3-fold: mỗi pipeline chọn cặp (cấu hình bộ rút gọn, cấu hình bộ phân lớp) có tổng G-mean
   trong lớn nhất (6 × 6 ô; bộ rút gọn chạy 6 lần mỗi fold trong). Rồi chạy lại bộ rút gọn với cấu hình đã chọn trên
   toàn bộ phần huấn luyện ngoài, đánh giá trên fold ngoài.
6. Ghi theo block: như FIELDS của e1b_run, thêm cấu hình đã chọn, reduct (chỉ số thuộc tính), |B|, thời gian rút gọn.
7. Phân tích chốt trước (17 bộ thật, cấp dataset, G-mean và độ nhạy lớp kém nhất):
   (a) chính: P4 − `OEFRSI+GranW`, P4 − `NDERR+GranW`; Holm trên 2 so sánh mỗi độ đo; Δ, W/T/L, Wilcoxon hai phía
       (zsplit), HL + KTC 95%.
   (b) phụ: `SVM_bal_T@B4` (E1c) − `OEFRSI+SVMbal`, `SVM_bal_T@B4` − `NDERR+SVMbal` (cùng SVM, khác tập con);
       |B| trung bình; thời gian rút gọn.
8. Quy tắc diễn giải chốt trước: báo đúng kết quả theo từng hướng. P4 hơn có ý nghĩa → bằng chứng tiêu chí gắn với bộ
   phân lớp tốt hơn tiêu chí mất cân bằng đã công bố khi cùng bộ phân lớp. Không khác biệt → nêu đúng như vậy, kèm |B|.
   Đối thủ hơn → báo trung thực và giải thích bằng cơ chế của đối thủ. Không đổi GranW-B, lưới hay đối thủ theo kết quả.
   Sửa thủ tục (2026-12-24, trước khi có kết quả nào trong e1j_out): ghi `e1j_out/<name>__s<seed>.csv` (một file mỗi
   cặp dataset–seed) để chạy song song theo seed; nội dung từng dòng không đổi. Đã kiểm: block Hepatitis s42 f1 của bản
   mới trùng bản smoke cũ ở mọi cột trừ cột thời gian.
   Sửa thủ tục 2 (2026-12-25, sau lần chạy đầu; lúc kiểm lần chạy đã in trung bình G-mean tạm của bốn pipeline trên các block có sẵn, chưa chạy kiểm định nào; sửa này chỉ là lỗi kỹ thuật, không phụ thuộc kết quả): `SimpleImputer` của sklearn bỏ
   cột thiếu toàn bộ trong phần huấn luyện, làm Anneal (s43 f5, fold trong) lỗi kích thước. Cột như vậy giữ lại thành
   hằng số 0 (khoảng cách 0 với mọi cặp, không bao giờ có ích). Đã kiểm: block Anneal s42 f1 và Heart_Hungarian s42 f2
   chạy lại bằng mã mới trùng e1j_out ở mọi cột trừ thời gian; các block đã xong không gặp cột rỗng nên không đổi.
   Chạy tiếp (resumable) các block còn thiếu: Anneal s43 f5, Heart_Hungarian s44–s46.
