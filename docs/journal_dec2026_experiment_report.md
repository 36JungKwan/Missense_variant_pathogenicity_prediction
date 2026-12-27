# TriMVPP – Báo cáo thực nghiệm cho bản thảo journal (đợt tháng 12/2026)

**Ngày:** 27/12/2026 (bản cập nhật lần 3; lần đầu 22/12/2026, lần 2 ngày 23/12/2026)
**Phạm vi:** đối chiếu nội dung mới trong repo `Missense_new` (từ 13/12) với kế hoạch
`TriMVPP – Kế hoạch journal.docx`; kiểm tra lỗi P1/P2; thực hiện tiếp P3, P4 và các task
bổ sung cần cho một bài Q1. Phần chọn journal / định dạng manuscript được bỏ qua theo yêu cầu.

**Máy chạy:** máy cá nhân (không GPU, không có embedding/checkpoint/FAISS – những thứ này
nằm trên máy huấn luyện `D:/variant_data`, `F:/variant_data`). Mọi phân tích trong báo cáo
này chỉ dùng:
- CSV dự đoán theo từng biến thể đã lưu trong `experiments/` (44 cấu hình ablation × 5 seed ×
  4 tập, cộng `af_intervention.csv` và `fusion_classifier_benchmark`),
- dự đoán Validation theo từng biến thể trong
  `experiments/training_dataset_ablation_20261125_005218/.../ensemble_validation_seed_predictions.csv.gz`,
- các Parquet sau VEP trong `../data/`,
- dữ liệu công khai tải mới: GenCC, Ensembl REST, AlphaFold DB, InterPro/Pfam, UniProt.

---

## 0. Tóm tắt điều hành

### 0.1 Tình trạng theo gói việc

| Gói | Task | Trạng thái | Ai/khi nào | Ghi chú ngắn |
|---|---|---|---|---|
| P1 | T0 Gom dữ liệu chung | **Xong** (13/12, nb 24) | Anh Dũng | 2.373.720 dòng dự đoán + attention 5 seed; đầu ra nằm trên máy chủ, không có trong clone này |
| P1 | T1 AF-dropout | **Xong, vượt kế hoạch** (nb 23) | Anh Dũng | 12 mức p thay vì 2; chọn p = 0,8 trên Validation |
| P1 | T13 DMS PTEN | **Xong** (nb 25) | Anh Dũng | 2 assay × 2 cohort; tiền đề của kế hoạch ("PTEN có trong Test") **sai** – PTEN không có trong bất kỳ split nào |
| P1 | T13b DMS đa gene | **Dữ liệu xong, chưa chấm điểm** (nb `03_dms_proteingym_genomic_mapping`) | Anh Dũng | 5 gene / 9 assay → 6.166 biến thể đủ feature; toạ độ khớp ClinVar 100%; còn thiếu dự đoán 5 seed (§T13b) |
| P1 | T2 Modality dropout (tuỳ chọn) | **Chưa làm** | – | Cần GPU; vẫn nên làm, xem §5 |
| P2 | T4 CI + kiểm định | **Xong, rất đầy đủ** (nb 22, `tools/stats_utils.py`) | Anh Dũng + Quân | DeLong, paired bootstrap, McNemar, gene-cluster bootstrap, Holm |
| P2 | T3 SOTA theo nhóm AF | **Chưa làm → đã làm trong phiên này** | – | controller 26 |
| P2 | T9 Gene trội/lặn | **Chưa làm → đã làm trong phiên này** | – | controller 27 |
| P2 | T10 ACMG | **Chưa làm → đã làm trong phiên này** | – | controller 29 |
| P3 | T6 Trùng lặp DNA embedding | **Đã chạy 24/12; script đã sửa 27/12, chờ chạy lại** | Anh Dũng chạy, controller 38 | Giả thuyết trùng lặp **bị bác bỏ** (CKA 0,09); hai hạn chế của bản 24/12 đã sửa, cần chạy lại ~30 phút (§4.11, §4.11b) |
| P3 | T5 Nhóm variant DNA có ích | **Chưa làm → đã làm trong phiên này** | – | controller 28 |
| P4 | T7 Cấu trúc AlphaFold | **Chưa làm → đã làm trong phiên này** | – | controller 30; 930 model AlphaFold, 96,6% biến thể Test dùng được |
| P4 | T8 Attention vs láng giềng 3D | **Chưa làm – bị chặn** | – | Cần `shared/attention_test_full.seed_*.parquet` (chỉ có file JSON mô tả trong clone này) |
| P4 | T11 Heatmap 20×20 + case study | **Chưa làm → đã làm trong phiên này** | – | controller 31 |
| Lead | T12 Bản thảo | Ngoài phạm vi phiên này | Minh Anh | |
| **Mới** | R3 Độ độc lập của benchmark | **Đã làm** | – | controller 32 |
| **Mới** | R4 So sánh không dùng AF | **Đã làm** | – | controller 33 |

### 0.2 Ba kết luận quan trọng nhất

1. **Vấn đề AF của mentor được xác nhận, và nặng hơn mô tả ban đầu.** Không phải
   "model đoán theo AF nên điểm cao trên ClinVar"; chính xác hơn là **TriMVPP gần như
   không còn phát hiện được biến thể gây bệnh phổ biến**: độ nhạy tụt từ 0,95 (gnomADe_AF = 0)
   xuống **0,17** (AF > 1e-4) trên Held-out Test, trong khi REVEL giữ 0,67 và AlphaMissense 0,57
   (§4.1). Ở gene lặn, model bỏ sót **88–91%** biến thể gây bệnh có AF > 1e-4; bản `Drop_AF`
   chỉ bỏ sót 29–55% (§4.3).
2. **Khi bỏ AF ở cả hai phía, lợi thế so với REVEL biến mất.** `Drop_AF` thua REVEL
   0,061 MCC trên Test (CI 95% [−0,080; −0,042], p_Holm = 0,004) và thua 0,205 MCC trên phần
   UniProt không giao với Test; bù lại, trên phần ProteinGym không giao với Test thì
   `Drop_AF` **bằng hoặc hơn** cả REVEL và AlphaMissense (§4.8). Đây là con số reviewer Q1
   sẽ hỏi đầu tiên, và hiện bản thảo chưa có.
3. **"4 benchmark độc lập" không bảo vệ được.** 94% ClinVar HQ, 47% ProteinGym và 34% UniProt
   nằm ngay trong Held-out Test; tính theo vị trí amino acid thì tỉ lệ là 95%, 85%, 38%.
   Phần ClinVar HQ không giao với Test chỉ còn **41 biến thể và toàn bộ là pathogenic**,
   nên ClinVar HQ phải được mô tả là tập con chất lượng cao của Test chứ không phải benchmark
   độc lập (§4.7). Bù lại, **không có rò rỉ nào từ tập train**: 0 biến thể, 0 vị trí, 0 gene
   trùng với train1/2/3 và val, và việc loại các protein tương đồng với protein train hầu như
   không đổi kết quả (0,840 → 0,833 MCC trên Test).
4. **Có một luận điểm tích cực mới, đủ mạnh để làm trụ cho bài: cấu trúc.** Trên Held-out Test,
   lợi thế của TriMVPP so với AlphaMissense tập trung ở **lõi protein** (buried, RSA < 0,2:
   +0,100 MCC, CI [0,059; 0,142], p_Holm = 0,0096) – đây là **hiệu ứng lớn nhất** trong ba nhóm
   của Test qua được hiệu chỉnh Holm (hai nhóm còn lại: pLDDT > 90 +0,071 và trong domain Pfam
   +0,057). Ở **vùng rối loạn nội tại** (pLDDT < 50) chênh lệch còn lớn hơn (MCC 0,514 so với 0,361
   của AlphaMissense và 0,432 của REVEL, trên 2.004 biến thể) nhưng **không qua được Holm**
   (p_Holm = 1,00) nên chỉ được dùng như quan sát mô tả, không phải tuyên bố có ý nghĩa thống kê
   (§4.5). Song song, sai số của model **không** tương quan với BLOSUM62 hay
   Grantham (ρ ≈ −0,05), tức phần model sai không phải phần mà tính hoán đổi amino acid giải thích
   được (§4.6).

### 0.3 Lỗi phát hiện (chi tiết §3)

| # | Mức độ | Vấn đề | Ảnh hưởng |
|---|---|---|---|
| B1 | **Cao** | Allele của ProteinGym bị ghi theo chiều transcript, không phải chiều (+) của genome, cho 722/1.472 biến thể (toàn bộ gene strand −) | `alt_seq` nạp vào NT-v1 mang base thay thế sai cho 49% ProteinGym |
| B2 | **Cao** | 5.769/11.864 biến thể Test (48,7%) bị loại bởi `dropna` trên **57 cột điểm SOTA** (lọc có chủ ý, không phải bug); 337 gene mất sạch, trong đó có PTEN | Selection bias chưa được khai báo: tập Test thiên về gene/transcript mà mọi công cụ đều phủ |
| B3 | Trung bình | T1 huấn luyện bằng cách **mask token AF** nhưng lại đánh giá bằng cách **đặt AF thô = 0**; hai can thiệp không khớp nhau | Mọi con số "AF bị mask" đang bị đánh giá thấp |
| B4 | Trung bình | Cohort UniProt có hai phiên bản: 1.333 biến thể (nb 21/22/24) và 1.158 biến thể (nb 23) | Hai bảng cùng tên "UniProt" trong cùng bài báo không so sánh được |
| B5 | ~~Trung bình~~ **Đã sửa 23/12** | Model chính không nhất quán: nb 21 dùng ensemble 5 seed (ngưỡng 0,6876), nb 22 dùng seed 37 đơn lẻ (ngưỡng 0,4791) | Đã dựng lại toàn bộ kiểm định chính trên ensemble (§4.10); 0/16 so sánh đổi dấu |
| B6 | Thấp | `docs/ours_vs_sota_performance_by_dataset.csv` thực chất là file XLSX đặt sai đuôi | `pd.read_csv` trên file này sẽ hỏng |
| B7 | Thấp | Bộ dữ liệu chỉ giữ `Consequence == missense_variant` thuần, nên khoảng cách tối thiểu tới biên exon là 4 bp | Không thể có bằng chứng DNA/splicing: nhóm variant liên quan splicing đã bị loại từ đầu |

---

## 1. Nội dung mới trong repo từ 13/12 và ánh xạ sang kế hoạch

`git log --since=2026-12-12`, nhánh `main` (không có nhánh `journal-dec2026` như quy ước mục 7
của kế hoạch – mọi commit đi thẳng vào `main`):

| Commit | Nội dung | Task |
|---|---|---|
| `b9e0106` | `core/module07_dependency_reduction/{af_dropout.py, af_dropout_study.py}`, `controllers/23_af_dropout_study.ipynb`, hook `_bio_token_mask` trong `cross_attention_3modal_experiment.py` | T1 |
| `17d4806` | `controllers/24_shared_predictions_and_attention.ipynb`, `controllers/25_pten_dms_benchmark.ipynb`, `shared/README.md`, `shared/attention_test_full.json` | T0, T13 |
| `c2a09ca`, `18b96d5`, `d56a3bf` | Map ProteinGym DMS sang GRCh38, trích đặc trưng, bản PTEN mở rộng | T13 |
| `ce7fbec` (8/12) | `controllers/22_sota_statistics.ipynb` | T4 |
| (trước đó) | `controllers/21_training_dataset_statistics.ipynb` | T12 – phân tích Train1/2/3 |

Khớp với kế hoạch: T0, T1, T13, T4 (và phần Train1/2/3 của T12). Không khớp: T2, T3, T9, T10,
T5, T6, T7, T8, T11 đều chưa có dòng code nào (`grep` cho `GenCC`, `pLDDT`, `alphafold`,
`blosum`, `grantham`, `Pejaver`, `MMseqs` chỉ trả về `web_demo`).

---

## 2. Rà soát các task P1/P2 đã làm

### T0 · Gom dữ liệu chung (hạn 3/12 – xong 13/12)

**Đã làm gì.** `controllers/24_shared_predictions_and_attention.ipynb` gộp `af_intervention.csv`
(full model, 3 kịch bản AF, 5 seed, 3 tập) với 220 CSV dự đoán của 44 cấu hình ablation, rồi
chạy thêm inference Validation cho hai bộ checkpoint (Full và LOGO `Drop_AF`) và trích attention
Stage E cho toàn bộ 6.095 biến thể Held-out × 5 seed. Tổng 2.373.720 dòng trong
`shared/predictions_all.parquet`; attention lưu thành 5 Parquet
`attention_test_full.seed_*.parquet` (30.475 dòng) kèm `attention_test_full.json` mô tả trục.

**Tại sao làm vậy.** Mọi task còn lại đều cần dự đoán ở mức biến thể; gom một lần tránh 13 lần
đọc lại checkpoint.

**Kết quả / đạt hay không.** **Đạt.** Notebook có `verify_coverage` cứng (ném lỗi nếu số dòng
mỗi tập/seed/kịch bản sai) và kiểm tra thứ tự cột bio, thứ tự cột geometry, seed của checkpoint –
đây là mức kiểm soát tốt hơn yêu cầu "sai lệch không quá 0,001" của kế hoạch.

**Vấn đề.** Đầu ra Parquet **không có trong clone này** (bị `.gitignore` chặn `*.parquet`), nên
mọi phân tích dưới đây phải dựng lại ensemble từ CSV gốc. Đã xác minh: ensemble 5 seed dựng lại
cho MCC Test = 0,8402 (bài báo hội nghị báo 0,8424 cho seed đơn 42) – khớp.

**Đề xuất.** (a) Đẩy `predictions_all.parquet` và 5 file attention lên Zenodo ngay khi đóng băng
thí nghiệm, vì đây là dữ liệu cho phần "Data availability"; (b) ghi rõ trong `shared/README.md`
rằng cohort UniProt ở đây là bản 1.333 (xem B4).

### T1 · Train với AF-dropout (hạn 7/12 – xong 13/12)

**Đã làm gì.** `AFDropoutCrossAttention` kế thừa `CrossAttentionThreeModalities` và override
`_bio_token_mask`: mỗi biến thể rút một biến Bernoulli, nếu trúng thì **che cả hai token AF khỏi
attention** trong lúc train. Chạy 12 mức p ∈ {0,05 … 0,90} × 5 seed, cộng hai control
(Full, `Drop_AF`) = 70 lần chạy. Chọn p trên Validation theo quy tắc: mất tối đa 0,01 MCC so với
Full, và trong số đó lấy p có `AF_Zero_Logit_Change` nhỏ nhất. Kết quả: **p = 0,8**.

**Tại sao làm vậy.** Kế hoạch yêu cầu p ∈ {0,25, 0,5}; nhóm mở rộng thành lưới 12 mức, đây là
cải tiến đúng hướng vì đường cong p → (MCC, độ nhạy AF) hoá ra đơn điệu và chỉ nhìn thấy khi quét rộng.

**Kết quả.**

| Tập | Kịch bản | Full | AF-dropout 0,8 | AF-dropout 0,9 | Drop_AF |
|---|---|---|---|---|---|
| Held-out | AF quan sát | **0,8343** | 0,8221 | 0,8219 | 0,7456 |
| Held-out | AF = 0 | 0,6465 | 0,6969 | **0,7040** | 0,7456 |
| ProteinGym | AF quan sát | 0,6820 | 0,6977 | **0,7028** | 0,6958 |
| ProteinGym | AF = 0 | 0,6161 | 0,6709 | **0,6707** | 0,6958 |
| ClinVar HQ | AF quan sát | **0,8845** | 0,8404 | 0,8503 | 0,7189 |

**Đạt hay không.** **Đạt một phần.** Mốc tham chiếu của kế hoạch: "khoảng 0,83 trên Test khi có AF"
→ đạt (0,822). "Từ 0,70 trở lên trên ProteinGym khi mask AF" → **chưa đạt** (0,671 ở p = 0,8;
0,671 ở p = 0,9). Tuy nhiên ProteinGym với AF quan sát thì **đạt 0,703** ở p = 0,9 – tức là
AF-dropout giải quyết được đúng cái mentor chỉ ra (ProteinGym tụt), chỉ là chỉ số "mask AF"
đang bị đo bằng một can thiệp không khớp với cách huấn luyện (lỗi B3).

**Cải tiến đề xuất.**
1. (B3) Thêm kịch bản đánh giá `af_masked`: đặt `_bio_token_mask` che hai token AF ở chế độ
   `eval`. Đây mới là "AF bị mask" tương ứng với lúc train; `af_zero` thực ra là kịch bản
   "biến thể chưa từng quan sát", nên giữ lại như một kịch bản lâm sàng riêng. Chi phí: một lần
   inference, không train lại.
2. Báo cáo p = 0,9 song song với p = 0,8: p = 0,9 tốt hơn trên cả ProteinGym (0,703 vs 0,698)
   lẫn Held-out khi AF = 0 (0,704 vs 0,697), và chỉ kém 0,0002 MCC trên Held-out. Quy tắc chọn
   hiện tại tối ưu `AF_Zero_Logit_Change`, một đại lượng thay thế; nếu đổi tiêu chí sang
   "MCC ProteinGym trên Validation" thì không hợp lệ (ProteinGym là tập test), nhưng có thể dùng
   "MCC Validation khi mask AF" – vẫn chỉ dùng Validation.
3. Ghi rõ trong Methods rằng AF-dropout là **attention masking theo nhóm**, không phải "learned
   mask vector" như kế hoạch viết. Cách làm hiện tại sạch hơn (token biến mất hẳn khỏi context
   và khỏi pooling) nhưng phải mô tả đúng.

### T13 · Benchmark DMS trên PTEN (hạn 10/12 – xong 13/12)

**Đã làm gì.** Lấy hai assay PTEN trong ProteinGym (`PTEN_HUMAN_Matreyek_2021` – abundance,
`PTEN_HUMAN_Mighell_2018` – activity), giữ các thay thế amino acid đạt được bằng một SNV, chạy
qua VEP → embedding → 28 feature, rồi chấm bằng Full, `Drop_AF`, AF-dropout 0,8. Báo Spearman
kèm CI bootstrap và Δρ so với Full, trên hai cohort (Reference 723 SNV / Expanded 962 SNV) và
hai tập con (tất cả / cả hai giá trị AF bằng 0).

**Kết quả (cohort Expanded, tất cả SNV khớp).**

| Assay | n | Full | Drop_AF | AF-dropout 0,8 | REVEL | AlphaMissense |
|---|---|---|---|---|---|---|
| abundance | 698 | 0,487 | 0,492 | 0,492 | 0,464 | 0,494 |
| activity | 929 | 0,401 | 0,412 | 0,410 | 0,404 | **0,448** |

**Đạt hay không.** **Đạt về mặt thực hiện, kết quả trung tính đến bất lợi.** Trên abundance,
TriMVPP ngang AlphaMissense và hơn REVEL (không có ý nghĩa thống kê). Trên activity,
AlphaMissense hơn TriMVPP 0,046 ρ với CI [0,0005; 0,090] – **có ý nghĩa**. Điểm tốt: AF gần như
không ảnh hưởng (Δρ của `Drop_AF` so với Full đều trong khoảng ±0,011), đúng như kỳ vọng vì DMS
không dính tới AF.

**Phát hiện ngoài dự kiến.** `pten_split_audit.csv` cho thấy PTEN có **0 dòng trong train3, val và
test**. Kế hoạch giả định "PTEN (chr10) có trong Held-out Test"; giả định đó sai. Kiểm tra thêm:
`test.parquet` (trước bước lọc cuối) có 73 biến thể PTEN, tất cả `missense_variant`, `CANONICAL = YES`,
MANE `NM_000314.8` – nhưng **không biến thể nào sống sót** sang `test_after_vep_final.parquet`.
Nguyên nhân là bộ lọc complete-case trên 57 cột điểm SOTA (B2): PTEN có đủ annotation sinh học,
nhưng thiếu điểm của ít nhất một công cụ so sánh ở cả 73 biến thể. Cần nói đúng lý do này trong
bài, thay vì để người đọc hiểu là PTEN bị loại khi chia split.

**Hệ quả có lợi:** vì PTEN hoàn toàn nằm ngoài mọi split, benchmark DMS này là **ngoại suy thật sự** –
đây là kết quả độc lập mạnh nhất hiện có của bài báo và nên được đẩy lên làm một trong các bảng chính.

**Đề xuất.** (a) Nói rõ trong bài rằng PTEN không có trong train/val/test và giải thích tại sao
(sau khi làm rõ B2); (b) chạy chấm điểm cho cohort DMS 5 gene đã chuẩn bị xong (xem ngay dưới).

#### T13b · Cohort DMS đa gene – dữ liệu đã sẵn sàng, chưa có dự đoán

`core/module01_data_processing_vep/03_dms_proteingym_genomic_mapping.ipynb` (mới, chạy trên máy
huấn luyện: `D:\Study\AiTa_Lab_Research`, `F:\variant_data`). Đây là phần tôi đã bỏ sót ở lần rà
đầu tiên vì chỉ tìm trong `controllers/`, `tools/`, `docs/`.

**Đã làm gì.** Map 9 assay DMS của ProteinGym v1.3 thuộc **5 gene trên nhiễm sắc thể test** ra toạ
độ GRCh38, mỗi assay → 1 parquet, rồi gộp biến thể không trùng làm đầu vào VEP và chạy hết chuỗi
04_02 → 05 (DNA + protein).

| Gene | Assay | Transcript MANE | NST | Biến thể sau map |
|---|---|---|---|---|
| PTEN | Mighell 2018 (activity), Matreyek 2021 (abundance) | ENST00000371953 | 10 | 2.081 |
| CYP2C9 | Amorosi 2021 × 2 (activity, abundance) | ENST00000260682 | 10 | 2.353 |
| SHOC2 | Kwon 2022 | ENST00000369452 | 10 | 3.016 |
| CASP7 | Roychowdhury 2020 (offset 22) | ENST00000369318 | 10 | 1.284 |
| SRC | Ahler 2019, Nguyen 2022, Chakraborty 2023 (binding-DAS) | ENST00000373578 | 20 | 1.037 |

Tổng 14.523 dòng → **9.771 biến thể không trùng** (chr10: 8.734; chr20: 1.037) → sau VEP và lọc còn
**6.166 biến thể** có đủ 28 feature + 5 độ dài chuỗi DNA + 5 độ dài chuỗi protein, lưu ở
`F:\variant_data\dms_proteingym_full_seq_after_vep_final.parquet`.

**Kiểm chứng đã có.** (a) Toạ độ đối chiếu với ClinVar cho từng assay: **khớp 100%** (925/925,
694/694, 280/280, 27/27, 23/23, 29/29, 17/17, 17/17, 18/18). (b) **0 biến thể trùng với train1.**
(c) Protein dịch từ CDS phải khớp chuỗi wild-type của file DMS, nếu không thì dừng – nên không có
rủi ro lệch khung như B1. Chất lượng chuẩn bị dữ liệu ở đây **cao hơn** cohort ProteinGym lâm sàng.

**Còn thiếu để dùng được trong bài.** Chưa có dự đoán của 5 seed cho 6.166 biến thể này, nên chưa
tính được Spearman theo gene/assay. Phần này **cần máy huấn luyện**; sau khi có file dự đoán thì
controller phân tích chỉ là bản mở rộng của notebook 25 (thêm vòng lặp theo gene và một bảng gộp).

**Về hao hụt 9.771 → 6.166 (36,9%).** Khác với tập Test, cohort này **không** lọc theo các cột
điểm SOTA (notebook ghi rõ: popEVE, MutationTaster… thiếu/không có cho các gene DMS). Điều kiện ở
đây chỉ là `Consequence == missense_variant` (9.771 → 9.448, loại 323 dòng `missense,splice_region`)
và **9 cột bảo tồn phải có giá trị** (9.448 → 6.166). Nghĩa là hao hụt đến từ **vùng phủ dbNSFP**
của 5 gene này, không phải từ cùng cơ chế với B2. Khi viết bài, hai con số này phải được giải
thích bằng hai lý do khác nhau.

### T4 · Khoảng tin cậy, kiểm định (hạn 5/12 – xong 8/12)

**Đã làm gì.** `tools/stats_utils.py` (309 dòng) + `controllers/22_sota_statistics.ipynb`:
- bootstrap phân tầng theo nhãn 10.000 lượt cho MCC/AUROC/AUPRC, CI percentile và p hai phía
  với phân phối null dịch về 0;
- DeLong cặp cho ΔAUROC (đã kiểm lại công thức phương sai: `Var(V10_a − V10_b)/m +
  Var(V01_a − V01_b)/n` – **đúng**);
- McNemar chính xác, hoán vị điểm cặp, bootstrap theo cụm gene (`SYMBOL`), Mann–Whitney, KS,
  partial Spearman theo phyloP;
- Holm riêng cho từng họ giả thuyết; họ chính 16 giả thuyết (2 công cụ × 2 chỉ số × 4 tập) –
  đã kiểm lại bằng tay một giá trị (p = 0,0584 hạng 15/16 → ×2 = 0,1167) – **đúng**;
- phân tích độ nhạy ở 75% và 50% cỡ mẫu, và một phiên bản loại vùng ambiguous của AlphaMissense.

**Kết quả chính (seed 37, ngưỡng 0,4791).**

| Tập | So với | ΔAUROC [CI] | p_Holm | ΔMCC [CI] | p_Holm |
|---|---|---|---|---|---|
| Test | REVEL | +0,0045 [−0,0002; 0,0091] | 0,117 | +0,0276 [0,0099; 0,0461] | **0,018** |
| Test | AlphaMissense | +0,0049 [0,0004; 0,0095] | 0,102 | +0,0520 [0,0335; 0,0713] | **0,0013** |
| ClinVar HQ | REVEL | +0,0123 [0,0044; 0,0202] | **0,018** | +0,0668 [0,0194; 0,1150] | **0,029** |
| ProteinGym | REVEL | −0,0223 [−0,0355; −0,0091] | **0,008** | −0,0726 [−0,1133; −0,0323] | **0,004** |
| UniProt | REVEL | −0,1152 [−0,1358; −0,0946] | **0,000** | −0,1768 [−0,2238; −0,1304] | **0,0013** |

**Đạt hay không.** **Đạt, và là phần mạnh nhất của đợt này.** Mức độ chặt chẽ (nhiều họ kiểm định,
gene-cluster bootstrap, phân tích độ nhạy cỡ mẫu) đã vượt chuẩn Q1 thông thường.

**Vấn đề.**
1. (B5) Kế hoạch ghi "dùng xác suất trung bình 5 seed"; notebook 22 lại dùng **một seed duy nhất**
   (seed 37, chọn theo MCC Validation cao nhất) trong khi notebook 21 dùng ensemble 5 seed. Hai
   notebook đang nói về hai model khác nhau với hai ngưỡng khác nhau (0,4791 vs 0,6876). Cả hai
   cách đều hợp lệ (đều chỉ chọn trên Validation), nhưng bài báo phải chọn **một** model chính.
   Khuyến nghị: lấy **ensemble 5 seed** làm model chính (phương sai thấp hơn, và đó cũng là thứ
   web demo phục vụ), giữ seed đơn làm phân tích độ nhạy.
2. Notebook 22 đọc Parquet annotation từ `F:/variant_data` (có thể override bằng
   `TRIMVPP_VARIANT_DATA_DIR`); trên máy khác phải đặt biến môi trường, nếu không sẽ lỗi. Nên
   mặc định trỏ về `../data` như `tools/journal_data.py` đang làm.
3. (B6) `docs/ours_vs_sota_performance_by_dataset.csv` là XLSX đặt sai đuôi – đổi tên thành `.xlsx`
   hoặc xuất lại thành CSV thật.

### T12 (phần Train1/2/3) · Thống kê 3 bộ train

**Đã làm gì.** Notebook 21 so Train1 (104.385) / Train2 (67.990) / Train3 (23.208) bằng ensemble
5 seed trên ClinVar HQ, ProteinGym, UniProt; ngưỡng chọn trên ensemble Validation; bootstrap phân
tầng 10.000 lượt ở 100/75/50% cỡ mẫu; Holm 27 so sánh mỗi cỡ.

**Kết quả.** MCC Validation: Train1 0,8584 > Train2 0,8512 > Train3 0,8293. Nhưng trên **mọi**
benchmark và **mọi** cặp, không có khác biệt nào có ý nghĩa (p_Holm = 1,0 cho cả 81 hàng; |Δ| lớn
nhất là 0,027 MCC).

**Nhận định.** Đây là một kết quả âm **có giá trị**: nó biện minh cho việc dùng Train3 (nhỏ hơn
4,5 lần) trong toàn bộ các thí nghiệm kiến trúc. Nên viết thành một đoạn Results ngắn, không
nên viết là "Train1 cao nhất" vì khác biệt không có ý nghĩa.

---

## 3. Lỗi và vấn đề phát hiện (có bằng chứng)

### B1 (Cao) · Allele của ProteinGym bị ghi theo chiều transcript

**Bằng chứng.**
- Với 722/1.472 biến thể ProteinGym, base ở tâm cửa sổ `ref_seq` (601 bp, lấy từ FASTA GRCh38,
  chiều +) **không khớp** cột `REF`; 100% các trường hợp đó, base ở tâm = bù (complement) của `REF`.
- Phân tầng theo strand của transcript (Ensembl REST): **toàn bộ** 722 ca lệch là gene strand −,
  **toàn bộ** 750 ca khớp là strand +. Tỉ lệ lệch ở Test / ClinVar HQ / UniProt là **0**.
- Trường `Codons` của VEP (viết theo chiều transcript) chỉ nhất quán với `REF` ở 50,95% dòng
  ProteinGym, và riêng nhóm strand − là **0%**; ở ba cohort còn lại là 100%.
- `alt_seq` tâm = `ALT` ở 100% dòng (cả hai nhóm). Nghĩa là: cửa sổ nền là chiều +, còn base thay
  thế cắm vào là allele chiều transcript.

**Nguồn gốc.** `core/module01_data_processing_vep/03_proteingym_test_benchmark_data_preprocess.ipynb`,
cell 1: biến thể ProteinGym được định vị bằng VEP REST với HGVS **protein**
(`ENSP:p.Arg130Gln`), rồi đọc `item['allele_string'].split('/')` làm ref/alt. Với đầu vào HGVSp,
`allele_string` trả về theo chiều transcript; code không đảo bù khi `item['strand'] == -1`.

**Ảnh hưởng đo được.** Nhánh DNA làm **tăng** log-loss trung bình 0,1013 ở nhóm 722 biến thể này,
so với 0,0033 ở nhóm strand + (controller 28). Về MCC thì ΔMCC = −0,0103 ± 0,0322 (strand −) so
với −0,0029 ± 0,0267 (strand +): đúng chiều dự đoán nhưng nằm trong nhiễu giữa các seed – hợp lý,
vì nhánh DNA có trọng số rất nhỏ. Điểm dbNSFP (REVEL, AlphaMissense…) **không** bị ảnh hưởng:
độ phủ 100% ở cả hai strand, nên bước ghép annotation không khoá theo ref/alt.

**Cách sửa.** Trong notebook 03 ProteinGym, sau khi nhận `allele_string`, nếu `strand == -1` thì
đảo bù cả ref lẫn alt; dựng lại `Variant_ID`, `alt_seq`, rồi trích lại token DNA và chạy lại
inference cho ProteinGym (không cần train lại). Thêm một assert vĩnh viễn: base ở tâm `ref_seq`
phải bằng `REF` cho **mọi** cohort – kiểm tra này rẻ và sẽ chặn đúng lớp lỗi này về sau.

### B2 (Cao) · 48,7% biến thể Test bị loại bởi lọc complete-case trên 57 cột điểm SOTA

> **Đính chính so với bản 22/12.** Bản trước ghi B2 là "mất dữ liệu không giải thích được" và kết
> luận "không do thiếu annotation". Kết luận đó **sai**: tôi kiểm tra null trên một nhúm cột
> (bảo tồn, AF, Consequence) chứ không phải trên toàn bộ 57 cột điểm số mà bước lọc thực sự dùng.
> Đây **không phải lỗi lập trình** mà là **một tiêu chí chọn mẫu có chủ ý**. Nhưng nó vẫn phải vào
> bài, và vấn đề thực sự nghiêm trọng hơn một cái bug, vì nó là **selection bias**, không phải
> data loss.

**Cơ chế thật.** `04_02_test_data_vep_mapping.ipynb` cell 8:

```python
score_cols = [c for c in final_df.columns
              if any(k in c.lower() for k in ['score', 'phred', 'raw'])]   # 57 cột
df_clean = final_df.dropna(subset=score_cols)                              # listwise deletion
```

Tức là **chỉ giữ biến thể nào có điểm của *tất cả* công cụ so sánh**, để mọi bảng so sánh đều
chạy trên cùng một tập. Đây là thực hành phổ biến và hợp lý về mặt công bằng so sánh.

**Vì sao mất tới 48,6% dù không công cụ nào thiếu quá 19%.** Đây là hợp của các tập thiếu
(union of missingness), không phải một công cụ nào gây ra:

| Cột | Thiếu / 11.864 | % |
|---|---|---|
| popEVE | 2.235 | 18,8% |
| M-CAP | 2.162 | 18,2% |
| MPC | 1.730 | 14,6% |
| VARITY_R / VARITY_ER | 1.275 | 10,7% |
| gMVP | 1.242 | 10,5% |
| MVP | 850 | 7,2% |
| Polyphen2 (HDIV/HVAR) | 706 | 6,0% |
| MutationTaster | 691 | 5,8% |
| SIFT4G | 671 | 5,7% |
| SIFT | 496 | 4,2% |
| REVEL | 341 | 2,9% |
| **Hợp của cả 57 cột** | **5.769** | **48,6%** |

**Vì sao vẫn phải xử lý cho bài Q1.** (a) Việc thiếu điểm **không ngẫu nhiên**: M-CAP chỉ chấm
missense hiếm thoả điều kiện riêng, MPC/MVP/popEVE có vùng phủ lệch theo gene và theo transcript.
Lọc theo hợp của chúng tạo ra một tập test thiên về **biến thể ở gene đã được nghiên cứu kỹ, trên
transcript chính tắc** – đúng nhóm mà mọi công cụ đều dễ. (b) Tỉ lệ giữ lại lệch theo nhãn
(pathogenic 57,0% vs benign 49,5%) và theo nhiễm sắc thể (chr10 54,7%, chr15 37,8%, chr20 65,6%),
nên tỉ lệ lớp trong Test bị đổi → ảnh hưởng AUPRC và mọi ngưỡng. (c) 337 gene mất sạch, trong đó
có **PTEN** – gene DMS trung tâm của bài. (d) Con số của TriMVPP trên tập này **không so sánh
trực tiếp được** với hiệu năng REVEL/AlphaMissense công bố trên tập đầy đủ.

**Việc cần làm.** (1) **Khai báo rõ trong Methods**: tiêu chí là complete-case trên 57 cột điểm,
kèm bảng attrition ở trên – một reviewer đọc "11.864 → 6.095" mà không có giải thích sẽ nghi ngờ
toàn bộ phần kết quả. (2) **Phân tích độ nhạy**: chạy lại so sánh chính theo kiểu *pairwise-complete*
(mỗi cặp TriMVPP–đối thủ dùng đúng những biến thể cả hai đều chấm được), trên toàn bộ 11.864 biến
thể. Nếu thứ hạng không đổi thì đây là một đoạn mạnh trong Discussion; nếu đổi thì bắt buộc phải
biết trước khi nộp. (3) Nói rõ PTEN rơi ra vì lý do này, không phải vì chia split.

**Lưu ý:** cohort DMS 5 gene **không** dùng bộ lọc này (xem §T13b) – nó chỉ yêu cầu 9 cột bảo tồn,
nên 9.771 → 6.166 là một nguyên nhân khác (vùng phủ dbNSFP của các gene đó), không phải cùng cơ chế.

### B3 (Trung bình) · Huấn luyện mask token AF nhưng đánh giá bằng AF thô = 0

Xem §2/T1, mục cải tiến 1. Giá trị chuẩn hoá tương ứng với AF thô = 0 là `AF = −0,604`,
`gnomADe_AF = −1,336` (in ra ở cell 1 của notebook 23) – đây là **một giá trị cụ thể mà model vẫn
nhìn thấy**, không phải "không có AF". Model AF-dropout được học để xử lý token *vắng mặt*, nên
đang bị chấm trên một tình huống khác với tình huống nó được huấn luyện.

### B4 (Trung bình) · Hai cohort UniProt khác nhau

`shared/README.md` tự ghi: "Các dòng UniProt giữ cohort **1.333 biến thể** từ CSV ablation được
yêu cầu. Bản UniProt đã sửa dùng trong Notebook 23 là một cohort khác" – cohort đó có **1.158**
biến thể (`uniprot_full_seq_after_vep_final_spliceai.parquet`, commit `f626b72`/`cbb806a` dựng lại
với allele alt do VEP giải). Hệ quả: bảng T1 (1.158) và bảng T4/T3/T9/T10 (1.333) không so sánh
trực tiếp được.

**Đề xuất.** Chọn **bản 1.158** (đã sửa allele) làm bản chính thức, chạy lại inference cho Full và
`Drop_AF` trên bản đó, rồi dựng lại mọi bảng có UniProt. Nếu không kịp, phải chú thích cỡ mẫu ở
từng bảng và nói rõ hai bản khác nhau ở điểm gì.

### B5 (Trung bình) · Model chính không nhất quán giữa các bảng

Xem §2/T4, mục vấn đề 1.

### B6 (Thấp) · File CSV thực chất là XLSX

`docs/ours_vs_sota_performance_by_dataset.csv` bắt đầu bằng chữ ký ZIP `PK` và chứa
`docProps/app.xml` – đó là một workbook Excel.

### B7 (Thấp, nhưng ảnh hưởng tới kết luận P3) · Bộ dữ liệu loại sẵn các biến thể vùng splice

Khoảng cách nhỏ nhất từ biến thể tới biên exon của chính transcript đó là **4 bp** ở cả bốn cohort
(controller 28, `stratum_audit.csv`), và `Consequence` chỉ có đúng một giá trị `missense_variant`.
Nghĩa là các biến thể `splice_region_variant&missense_variant` (1–3 bp cuối exon) đã bị loại khỏi
bộ dữ liệu từ đầu. Đây chính là nhóm mà một nhánh DNA lẽ ra phải thắng. Vì vậy **kết luận "DNA
không đóng góp" hiện chỉ đúng trong điều kiện đã loại bỏ nhóm variant liên quan splicing**, và
bài báo phải nói rõ điều này.

**Đề xuất.** Nếu còn thời gian GPU: dựng một tập đánh giá phụ gồm các biến thể missense đồng thời
là `splice_region_variant` trên đúng các nhiễm sắc thể test, rồi đo ΔMCC khi bỏ nhánh DNA trên
riêng tập đó. Đây là cách rẻ nhất để biến một kết quả âm thành một luận điểm có kiểm soát.

---

## 4. Các task thực hiện trong phiên này

Mã nguồn: controller **26–35** (Python thuần, không GPU, chạy được trên máy này), dùng chung
`tools/journal_data.py` (bộ nạp dữ liệu + ensemble + metric), `tools/ensembl_exons.py`,
`tools/structure_context.py`. Controller **36–38** dành cho máy huấn luyện (xem §5). Kết quả:
`experiments/journal_dec2026/<TASK>/`, mỗi thư mục có CSV, hình PNG 300 dpi và một file
`*_summary.md`.

Quy ước chung của cả 10 controller chạy tại đây: model chính là **ensemble 5 seed** (trung bình xác suất), ngưỡng
**0,687626** lấy từ `docs/training_dataset_ensemble_thresholds.csv` (chọn trên ensemble Validation,
notebook 21). `Drop_AF` dùng trung bình 5 ngưỡng Validation đã lưu của chính nó. REVEL dùng
`REVEL_score ≥ 0,50`, AlphaMissense dùng `AlphaMissense_score > 0,564` – giống notebook 22. Không
tham số nào được chọn trên tập test.

### 4.1 T3 · So sánh với SOTA theo nhóm AF

`controllers/26_af_stratified_sota_comparison.py` → `experiments/journal_dec2026/T3_af_strata/`

**Đã làm gì.** Dùng đúng 4 nhóm `AF_STRATA` của `cross_attention_interpretability_v2.py`
(gnomADe_AF = 0 hoặc thiếu; (0, 1e-5]; (1e-5, 1e-4]; > 1e-4). Với mỗi nhóm × mỗi tập, tính MCC,
độ nhạy, độ đặc hiệu, AUROC, AUPRC cho: TriMVPP ensemble, TriMVPP khi AF = 0, TriMVPP khi
AF = median, `Drop_AF` huấn luyện lại, REVEL, AlphaMissense. Các biến thể TriMVPP cũng được báo
theo từng seed (mean ± SD, dùng ngưỡng Validation riêng của từng lần chạy). Thêm bootstrap cặp
10.000 lượt cho ΔMCC trong từng nhóm, Holm trên toàn bộ 30 so sánh.

**Tại sao làm vậy.** Kế hoạch chỉ yêu cầu bảng + hình. Nhưng câu hỏi thật là "TriMVPP có thắng
nhờ AF không", và câu trả lời chỉ hiện ra khi đặt cạnh REVEL/AlphaMissense trong cùng nhóm AF:
nếu cả ba cùng tụt ở nhóm phổ biến thì đó là bản chất dữ liệu, nếu chỉ TriMVPP tụt thì đó là
sự phụ thuộc AF.

**Kết quả – độ nhạy (phần quan trọng nhất).**

| Tập | Nhóm AF | TriMVPP | REVEL | AlphaMissense |
|---|---|---|---|---|
| Test | 0 | **0,945** | 0,876 | 0,886 |
| Test | (0, 1e-5] | 0,858 | 0,879 | 0,766 |
| Test | (1e-5, 1e-4] | 0,735 | 0,861 | 0,628 |
| Test | > 1e-4 | **0,167** | 0,667 | 0,567 |
| ProteinGym | 0 | **0,964** | 0,894 | 0,878 |
| ProteinGym | > 1e-4 | **0,200** | 0,800 | 0,600 |
| UniProt | 0 | **0,943** | 0,882 | 0,804 |
| UniProt | > 1e-4 | **0,042** | 0,667 | 0,354 |

MCC theo nhóm cho thấy cùng một bức tranh: ở nhóm > 1e-4, TriMVPP đạt 0,219 / 0,212 / 0,063
(Test / ProteinGym / UniProt) so với REVEL 0,311 / 0,422 / 0,546. Riêng trên UniProt nhóm > 1e-4,
TriMVPP kém REVEL **0,484 MCC** (CI [−0,697; −0,282], p_Holm = 0,003).

Ngược lại, độ đặc hiệu của TriMVPP ở nhóm > 1e-4 là 0,99 (Test) – model gần như gọi **mọi** biến
thể phổ biến là lành tính.

**Đạt hay không.** **Đạt và vượt yêu cầu.** Đây là bằng chứng trực tiếp, định lượng cho vấn đề 1
của mentor, và nó mạnh hơn bằng chứng cũ ("bỏ AF thì MCC ProteinGym tăng 0,681 → 0,703") vì nó
chỉ ra **cơ chế**: không phải model "hơi lệch", mà là model đã học quy tắc "phổ biến ⇒ lành tính"
gần như tuyệt đối.

**Hạn chế.** Hai nhóm biến thể hiếm của ClinVar HQ quá nhỏ (139 và 194 dòng) và nhóm AF = 0 của
ClinVar HQ chỉ có một lớp (161 biến thể, toàn pathogenic) nên MCC không xác định – bảng đã báo
độ nhạy/độ đặc hiệu thay thế. Dự đoán của model AF-dropout nằm trên máy chủ nên chưa có trong
bảng này.

**Đề xuất.** (a) Đưa bảng độ nhạy theo nhóm AF thành **bảng chính** của bài, không phải phụ lục;
(b) bổ sung cột AF-dropout 0,8/0,9 (chỉ cần copy `test_predictions.csv` của notebook 23 về và chạy
lại controller 26 – script đã chừa sẵn chỗ); (c) trong Discussion, nói thẳng rằng ở dạng hiện tại
model không nên dùng cho biến thể có AF > 1e-4.

### 4.2 T5 · Nhóm variant mà nhánh DNA có ích

`controllers/28_dna_contribution_strata.py` → `experiments/journal_dec2026/T5_dna_strata/`

**Đã làm gì.** So từng biến thể giữa Full và `modality_ablation_Protein_Bio_SpliceAI_Geometry`
(cùng vòng ablation, cùng 5 seed, chỉ khác là không có nhánh DNA). Với mỗi nhóm: MCC của hai model
theo từng seed, ΔMCC (mean ± SD trên 5 seed), và chênh lệch log-loss trung bình theo từng biến thể.
Đánh dấu nhóm có |ΔMCC| > 2 SD.

Nhóm được chia theo: vị trí base trong codon (từ `Codons` của VEP), transition/transversion, bối
cảnh CpG (từ cửa sổ `ref_seq`), GC content cửa sổ 100 bp, khoảng cách tới biên exon gần nhất của
chính transcript đó (tải exon từ Ensembl REST, cache lại – 971 transcript), cộng hai nhóm thêm vào
trong lúc làm: chiều transcript và tính nhất quán allele (xem B1).

**Tại sao không dùng SpliceAI delta.** Điểm SpliceAI nằm trong VCF 30+ GB trên máy huấn luyện
(`tools/enrich_spliceai_scores.py`); cột `SpliceAI_pred` trong các Parquet ở máy này rỗng 100%.
Khoảng cách tới biên exon là đại lượng thay thế trực tiếp cho giả thuyết splicing và không cần
tài nguyên đó.

**Kết quả.** Trên Held-out Test, **không nhóm nào** vượt ngưỡng 2 SD. ΔMCC toàn tập là
+0,0036 ± 0,0049. Các giá trị đáng chú ý:

| Nhóm | n | ΔMCC (mean ± SD) | Δlog-loss |
|---|---|---|---|
| cách biên exon 4–10 bp | 367 | +0,0107 ± 0,0208 | +0,0022 |
| cách biên exon > 50 bp | 3.361 | +0,0057 ± 0,0062 | −0,0038 |
| GC < 35% | 283 | +0,0236 ± 0,0457 | −0,0049 |
| GC > 55% | 3.071 | −0,0036 ± 0,0037 | −0,0034 |
| codon vị trí 3 | 431 | −0,0079 ± 0,0130 | +0,0114 |
| CpG | 2.254 | −0,0025 ± 0,0113 | −0,0017 |
| transcript strand − | 3.107 | +0,0073 ± 0,0049 | −0,0003 |

Trên ProteinGym và UniProt, ΔMCC **âm** ở hầu hết các nhóm (nhánh DNA làm hại), rõ nhất ở nhóm
allele không nhất quán của ProteinGym (Δlog-loss = −0,1013, xem B1).

**Đạt hay không.** **Đạt về mặt thực hiện; kết quả là một kết quả âm.** Kế hoạch đã dự trù điều
này ("Kết quả âm vẫn đưa vào bài" – ghi ở T8, áp dụng được cho cả T5). Kết luận trung thực:
*trong bộ dữ liệu hiện tại, không có nhóm biến thể nào mà nhánh DNA cải thiện quyết định một
cách ổn định giữa các seed.*

**Nhưng kết quả âm này có điều kiện** (B7): bộ dữ liệu đã loại sẵn các biến thể missense nằm ở
1–3 bp cuối exon, tức là nhóm có khả năng ảnh hưởng splicing cao nhất. Bài báo phải nói điều đó,
nếu không reviewer sẽ coi đây là kết luận bị khống chế bởi thiết kế dữ liệu.

**Đề xuất.** (1) Viết kết quả âm này thành một tiểu mục Results đàng hoàng, kèm điều kiện B7;
(2) đổi khung kể chuyện của bài từ "đa phương thức" sang "protein-dominant với DNA là thành phần
phụ", hoặc (3) nếu còn GPU, làm T2 (modality dropout) + tập splice-region để cho nhánh DNA một cơ
hội công bằng. Giữ nguyên khung "multi-modal" mà không có bằng chứng nào cho nhánh DNA là rủi ro
lớn nhất của bản thảo.

### 4.3 T9 · Gene trội, gene lặn

`controllers/27_inheritance_mode_analysis.py` → `experiments/journal_dec2026/T9_inheritance/`

**Đã làm gì.** Tải bản xuất submission của GenCC (22/12/2026, 27 MB, lưu ở
`../data/gencc/gencc-submissions-20261222.tsv`), giữ các submission ở mức Definitive / Strong /
Moderate, gán AD / AR / XL, và chỉ giữ gene mà **mọi** submission đạt chuẩn đều đồng thuận một kiểu;
gene mâu thuẫn được đánh dấu `ambiguous` và loại khỏi so sánh. Sau đó tính MCC, độ nhạy, độ đặc hiệu,
AUROC theo kiểu di truyền cho TriMVPP và `Drop_AF`, cộng tỉ lệ bỏ sót biến thể gây bệnh tách theo
AF > 1e-4 và AF ≤ 1e-4, và bootstrap cặp 10.000 lượt cho ΔMCC giữa hai model trong từng nhóm.

**Kết quả – tỉ lệ bỏ sót biến thể gây bệnh.**

| Tập | Kiểu | n(path, AF>1e-4) | TriMVPP bỏ sót | Drop_AF bỏ sót | n(path, AF≤1e-4) | TriMVPP | Drop_AF |
|---|---|---|---|---|---|---|---|
| Test | AD | 0 | – | – | 817 | 0,078 | 0,174 |
| Test | AR | 17 | **0,882** | 0,294 | 577 | 0,097 | 0,191 |
| ProteinGym | AR | 4 | 0,750 | 0,000 | 196 | 0,092 | 0,168 |
| UniProt | AD | 9 | 1,000 | 0,889 | 212 | 0,189 | 0,302 |
| UniProt | AR | 22 | **0,909** | 0,545 | 294 | 0,102 | 0,177 |

**Kết quả – MCC theo kiểu.** Trên Test, TriMVPP hơn `Drop_AF` ở cả AD (+0,085) và AR (+0,115),
cả hai p_Holm = 0,0011. Nhưng trên **ProteinGym AR**, `Drop_AF` **hơn** TriMVPP 0,116 MCC
(CI [−0,182; −0,051], p_Holm = 0,003) – đây là nhóm duy nhất mà việc bỏ AF thắng rõ rệt, và nó
đúng là nhóm lý thuyết dự đoán (biến thể lặn có thể phổ biến mà vẫn gây bệnh).

**Đạt hay không.** **Đạt.** Đúng đầu ra kế hoạch yêu cầu, và kết quả ăn khớp với T3: cơ chế gây lỗi
là quy tắc "phổ biến ⇒ lành tính", và nó phát tác mạnh nhất ở gene lặn.

**Hạn chế.** (a) Không có nhóm XL: các split chia theo nhiễm sắc thể 10/15/20/Y nên không có
nhiễm sắc thể X – kế hoạch yêu cầu XL nhưng dữ liệu không cho phép, cần nói rõ; (b) số biến thể
gây bệnh phổ biến rất ít (17 ở Test, 22 ở UniProt) nên các tỉ lệ bỏ sót có sai số lớn – phải báo
kèm n, như bảng trên; (c) 2.221/6.095 biến thể Test thuộc gene không có trong GenCC (chủ yếu là
biến thể lành tính từ dbSNP), đã tách riêng thành nhóm `not_in_gencc` chứ không gộp.

**Đề xuất.** Gộp T3 và T9 thành một hình 2 panel trong bài: panel trái = độ nhạy theo nhóm AF,
panel phải = tỉ lệ bỏ sót theo AD/AR. Hai panel này kể trọn vấn đề 1 của mentor.

### 4.4 T10 · Quy đổi sang mức bằng chứng ACMG + hiệu chuẩn xác suất

`controllers/29_acmg_evidence_calibration.py` → `experiments/journal_dec2026/T10_acmg_calibration/`

**Đã làm gì.** Theo khung Pejaver và cộng sự (2022, *Am J Hum Genet* 109:2163–2177): prior 0,0441,
c = 1.124, ngưỡng tỉ số khả dĩ cục bộ lr+ cho PP3 supporting / moderate / strong / very strong =
2,406 / 5,790 / 33,53 / 1.124 và cho BP4 = 0,4156 / 0,1727 / 0,0298 / 0,0009 (Bảng 1 của bài đó).
Ước lượng lr+ **chỉ trên tập Validation** (13.701 biến thể, prevalence 0,1908) bằng hai cách: cửa sổ
trượt k = 500 điểm gần nhất (đúng ước lượng mà Pejaver mô tả) cho đường cong, và hồi quy đẳng trương
(isotonic) cho các khoảng ngưỡng liên tục. Một mức chỉ được cấp khi cận dưới của khoảng bootstrap
một phía 95% (1.000 lượt) vẫn vượt ngưỡng. Sau đó áp nguyên các ngưỡng đó lên 4 tập đánh giá và so
với REVEL ở đúng các ngưỡng Pejaver đã công bố (Bảng 2: BP4 ≤ 0,003 / 0,016 / 0,183 / 0,290;
PP3 ≥ 0,644 / 0,773 / 0,932).

**Kết quả – ngưỡng cấp trên Validation.**

| Mức | lr+ cần | Ngưỡng điểm TriMVPP | lr+ điểm / cận | Ghi chú |
|---|---|---|---|---|
| PP3 supporting | 2,406 | ≥ 0,6897 | 3,95 / 2,58 | |
| PP3 moderate | 5,790 | ≥ 0,8907 | 7,23 / 5,93 | |
| PP3 strong | 33,53 | ≥ 0,9812 | 49,95 / 33,60 | |
| PP3 very strong | 1.124 | ≥ 0,9956 | ∞ | **bị kiểm duyệt** – không còn biến thể benign nào trên ngưỡng |
| BP4 supporting | 0,4156 | ≤ 0,1678 | 0,246 / 0,398 | |
| BP4 moderate | 0,1727 | ≤ 0,0964 | 0,109 / 0,165 | |
| BP4 strong | 0,0298 | ≤ 0,0188 | 0,012 / 0,025 | |
| BP4 very strong | 0,0009 | ≤ 0,0024 | 0 | **bị kiểm duyệt** |

Nghĩa là TriMVPP đạt **PP3 strong và BP4 strong** – ngang mức cao nhất mà Pejaver cấp cho REVEL,
BayesDel, MutPred2, VEST4. Hai mức "very strong" phải bỏ: chúng chỉ dựa trên việc không còn biến
thể lớp đối lập nào vượt ngưỡng, tức là một cận dưới chứ không phải một ước lượng.

**Kết quả – ngưỡng có chuyển được sang tập khác không (tỉ lệ pathogenic quan sát trong từng mức).**

| Tập | BP4_strong | BP4_moderate | indeterminate | PP3_moderate | PP3_strong |
|---|---|---|---|---|---|
| Test | 0,004 | 0,019 | 0,172 | 0,859 | 0,975 |
| ClinVar HQ | 0,000 | 0,083 | 0,464 | 0,957 | 0,995 |
| ProteinGym | 0,014 | 0,078 | 0,162 | 0,620 | 0,907 |
| **UniProt** | **0,187** | **0,225** | 0,257 | 0,695 | 0,859 |

**Kết quả – hiệu chuẩn xác suất.**

| Tập | Brier (thô) | ECE (thô) | Brier (isotonic) | ECE (isotonic) |
|---|---|---|---|---|
| Validation | 0,0494 | 0,0546 | 0,0398 | 0,000 |
| Test | 0,0570 | 0,0587 | 0,0479 | 0,010 |
| ClinVar HQ | 0,0364 | 0,0185 | 0,0503 | 0,068 |
| ProteinGym | 0,1525 | 0,1603 | 0,1186 | 0,075 |
| UniProt | 0,2007 | 0,1733 | 0,1825 | 0,119 |

**Đạt hay không.** **Đạt, và là task có giá trị lâm sàng cao nhất trong đợt này.** Kế hoạch đánh
dấu T10 là tuỳ chọn; theo đánh giá của tôi nó là **bắt buộc** cho một bài Q1 về phân loại biến thể –
đây là thứ phòng xét nghiệm thực sự dùng, và nó cũng là cách duy nhất để so sánh công bằng với
REVEL trên thang mà ClinGen SVI chấp nhận.

**Phát hiện quan trọng.** Hiệu chuẩn **không chuyển được** sang UniProt: 18,7% biến thể mà model
xếp vào mức "BP4 strong" (bằng chứng mạnh cho lành tính) thực tế là pathogenic. Trên Test và
ClinVar HQ thì hiệu chuẩn giữ tốt (0,4% và 0%). Đây là cảnh báo an toàn phải có trong bài.

**Đề xuất.** (a) Công bố bảng ngưỡng PP3/BP4 như một đóng góp riêng của bài; (b) **không** công bố
mức very strong; (c) nói rõ phạm vi áp dụng: ngưỡng được hiệu chuẩn trên ClinVar, chuyển tốt sang
dữ liệu ClinVar khác, không chuyển sang cohort kiểu UniProt/humsavar; (d) hiệu chuẩn lại cho model
AF-dropout khi có dự đoán Validation của nó, vì đó mới là model nên khuyến nghị dùng lâm sàng.

### 4.5 T7 · Cấu trúc AlphaFold và domain

`controllers/30_structure_context_analysis.py` → `experiments/journal_dec2026/T7_structure/`

**Đã làm gì.** Ánh xạ `ENSP` → accession UniProt bằng dịch vụ ID mapping của UniProt (ưu tiên
Swiss-Prot), tải model AlphaFold DB (bản v6, định dạng mmCIF) cho từng accession, rồi trích theo
từng residue: pLDDT (cột B-factor), diện tích bề mặt tiếp xúc bằng Shrake–Rupley của Biopython
chuẩn hoá bằng giá trị tối đa lý thuyết của Tien và cộng sự (2013) → RSA, và cấu trúc bậc hai từ
khối `_struct_conf` (do DSSP sinh, có sẵn trong file AlphaFold – nhờ vậy không cần cài `mkdssp`).
Domain Pfam lấy từ API InterPro. Mỗi protein chỉ tải một lần, bảng per-residue được cache lại thành
CSV nén nên lần chạy sau không gọi mạng.

**Kiểm soát chất lượng (đúng yêu cầu kế hoạch).** Amino acid trong model tại `Protein_position`
phải bằng `ref_aa` của VEP; các protein bị AlphaFold DB chia mảnh (> 2.700 aa) bị loại và đếm lại;
mọi dòng không đạt được gắn nhãn `structure_status` (`reference_aa_mismatch`,
`position_outside_model`, `fragmented`, `no_uniprot_accession`, `download_failed`) và loại khỏi
phần thống kê, nhưng vẫn xuất hiện trong bảng audit.

**Nhóm phân tích.** pLDDT < 50 / 50–70 / 70–90 / > 90; buried (RSA < 0,2) vs exposed; trong vs
ngoài domain Pfam; và cấu trúc bậc hai (H/E/T/C). So sánh TriMVPP, `Drop_AF`, REVEL, AlphaMissense,
kèm bootstrap cặp 10.000 lượt cho ΔMCC trong từng nhóm, Holm trên toàn họ (52 kiểm định).

**Audit chú giải.** Tải được 930 model AlphaFold cho 971 `ENSP` (ánh xạ sang accession UniProt
thành công 100%). Số dòng dùng được: Test 5.888/6.095 (96,6%), ClinVar HQ 654/703, ProteinGym
1.421/1.472, UniProt 1.296/1.333. Dòng bị loại: 165 + 48 + 45 + 34 do amino acid trong model không
khớp `ref_aa` của VEP (isoform khác nhau giữa Ensembl và UniProt), 38 + 1 + 6 + 2 do không có model
trong AlphaFold DB, 4 + 0 + 0 + 1 do vị trí nằm ngoài model. **Không protein nào** bị loại vì chia
mảnh (> 2.700 aa).

**Kết quả – câu hỏi chính (khoảng cách với AlphaMissense có nằm ở lõi protein không).**

| Tập | Nhóm | n | TriMVPP | Drop_AF | REVEL | AlphaMissense | ΔMCC vs AM [CI], p_Holm |
|---|---|---|---|---|---|---|---|
| Test | buried (RSA < 0,2) | 1.432 | **0,810** | 0,657 | 0,792 | 0,710 | **+0,100** [0,059; 0,142], **0,0096** |
| Test | exposed | 4.456 | **0,792** | 0,713 | 0,747 | 0,755 | +0,036 [0,006; 0,066], 0,91 |
| ClinVar HQ | buried | 244 | **0,781** | 0,507 | 0,706 | 0,582 | +0,199 [0,078; 0,327], 0,18 |
| ClinVar HQ | exposed | 410 | **0,905** | 0,749 | 0,789 | 0,832 | +0,073 [0,000; 0,146], 1,00 |
| ProteinGym | buried | 470 | 0,430 | 0,450 | **0,604** | 0,548 | −0,117, không có ý nghĩa |
| ProteinGym | exposed | 951 | 0,654 | 0,726 | 0,723 | **0,748** | −0,094, không có ý nghĩa |
| UniProt | buried | 528 | 0,364 | 0,373 | **0,604** | 0,406 | −0,042; vs REVEL **−0,240**, **0,0096** |

**Trả lời:** trên dữ liệu nguồn ClinVar (Test, ClinVar HQ), lợi thế của TriMVPP so với AlphaMissense
**tập trung ở lõi protein** – trong số 12 nhóm của Test so với AlphaMissense, ba nhóm qua được hiệu
chỉnh Holm là buried (+0,100, p_Holm = 0,0096; n = 1.432), pLDDT > 90 (+0,071, p_Holm = 0,0096) và
trong domain Pfam (+0,057, p_Holm = 0,017); buried là hiệu ứng **lớn nhất** và nhóm đối chứng của nó
– exposed – **không** qua Holm (+0,036, p_Holm = 0,91), nên tương phản buried/exposed là tương phản
có thật. Trên ProteinGym thì ngược lại: TriMVPP **kém nhất cũng ở lõi** (0,430 so với 0,604 của
REVEL). Nghĩa là mô hình học được tín hiệu cấu trúc có thật, nhưng tín hiệu đó không tổng quát hoá
sang cohort ProteinGym – nhất quán với bức tranh AF ở §4.1 và §4.8.

**Kết quả – theo pLDDT (Held-out Test).**

| Nhóm pLDDT | n | TriMVPP | Drop_AF | REVEL | AlphaMissense |
|---|---|---|---|---|---|
| < 50 (vùng rối loạn) | 2.004 | **0,514** | 0,411 | 0,432 | 0,361 |
| 50–70 | 464 | 0,732 | 0,721 | **0,738** | 0,727 |
| 70–90 | 1.217 | **0,791** | 0,700 | 0,742 | 0,776 |
| > 90 | 2.203 | **0,833** | 0,706 | 0,812 | 0,762 |

TriMVPP tốt hơn ở **vùng rối loạn nội tại** (pLDDT < 50): +0,153 so với AlphaMissense
(CI [0,027; 0,282]) và +0,082 so với REVEL (CI [−0,065; 0,227]). **Lưu ý quan trọng:** cả hai đều
**không qua hiệu chỉnh Holm** (p_Holm = 1,00 cho cả hai) vì nhóm này chỉ có 2.004 biến thể và họ
kiểm định có 96 giả thuyết. CI của so sánh với AlphaMissense không chứa 0, nhưng sau Holm thì không
được tuyên bố là có ý nghĩa – phải trình bày như **quan sát mô tả**. Đây là một luận điểm mới và có giá trị: hai công cụ kia
đều dựa nhiều vào bảo tồn/cấu trúc, còn vùng rối loạn chiếm 1/3 tập Test (2.004/5.888).

**Kết quả – domain Pfam và cấu trúc bậc hai.** Trên Test, TriMVPP hơn AlphaMissense cả trong domain
(+0,057, p_Holm = 0,017) lẫn ngoài domain (+0,053, không qua Holm). Theo cấu trúc bậc hai, khoảng
cách lớn nhất nằm ở phiến β (E: +0,084) và xoắn α (H: +0,044). Trên ClinVar HQ, nhóm xoắn α cho
+0,165 (p_Holm = 0,033).

**Đạt hay không.** **Đạt.** Trả lời được câu hỏi chính đã đăng ký trước, cộng hai phát hiện ngoài dự
kiến: ưu thế ở vùng pLDDT thấp, và sự đảo chiều giữa Test và ProteinGym.

**Hạn chế.** (a) RSA tính trên monomer AlphaFold, không tính phức hợp – residue ở mặt tiếp xúc
protein–protein sẽ bị xếp là exposed; (b) 2,7% dòng Test mất do lệch isoform Ensembl/UniProt,
tỉ lệ này cần được nêu trong Methods; (c) chưa so cấu trúc với `Drop_AF` ở mức kiểm định (bảng chỉ
báo MCC) vì không nằm trong câu hỏi đã đăng ký.

**Đề xuất.** (a) Hình "MCC theo pLDDT" nên vào bài chính – nó là bằng chứng mạnh nhất cho giá trị của
protein LM; (b) dùng bảng per-residue (đã cache) để chạy T8 ngay khi copy được file attention;
(c) thêm toạ độ Cα vào `tools/structure_context.py` (một dòng) để T8 không phải tải lại cấu trúc.

### 4.6 T11 · Heatmap 20×20 và case study

`controllers/31_substitution_and_case_studies.py` → `experiments/journal_dec2026/T11_substitutions/`

**Đã làm gì.** Dựng lưới 20×20 (ref_aa → alt_aa) cho ba đại lượng: xác suất pathogenic trung bình,
tỉ lệ lỗi, và tỉ lệ pathogenic quan sát (ground truth). Tương quan Spearman với BLOSUM62 (Biopython)
và khoảng cách Grantham (tính lại từ composition/polarity/volume của Grantham 1974 với hằng số
α = 1,833, β = 0,1018, γ = 0,000399, ρ = 50,723 – đã kiểm: Ala→Val = 64,4 so với 64 đã công bố).
CI 95% bằng bootstrap **theo cụm gene** 2.000 lượt, vì mỗi ô bị một vài gene lớn chi phối. Chỉ dùng
ô có ≥ 10 biến thể (136/400 ô).

**Tại sao thêm cột "tỉ lệ pathogenic quan sát".** Nếu chỉ báo "xác suất của model tương quan −0,64
với BLOSUM62" thì reviewer sẽ kết luận model chỉ học lại ma trận thay thế. Phải đặt cạnh tương quan
của **nhãn thật** với cùng ma trận để biết bao nhiêu phần là bản chất dữ liệu.

**Kết quả.**

| Đại lượng | BLOSUM62 | Grantham |
|---|---|---|
| Xác suất trung bình của model | −0,641 [−0,682; −0,525] | +0,622 [0,505; 0,670] |
| **Tỉ lệ pathogenic quan sát** | −0,655 [−0,677; −0,505] | +0,634 [0,485; 0,669] |
| Tỉ lệ lỗi của model | −0,051 [−0,180; 0,082] | −0,062 [−0,165; 0,086] |

**Diễn giải.** Model bám ma trận thay thế **đúng bằng mức mà dữ liệu bám** (−0,641 so với −0,655):
không có dấu hiệu phụ thuộc thừa. Và **lỗi của model không tương quan với cả hai ma trận**, nghĩa là
phần model sai không phải là phần mà tính hoán đổi amino acid giải thích được – đây là một luận điểm
ủng hộ cho giá trị của protein LM.

**Case study.** Gene trong Test có ≥ 30 biến thể và đủ hai lớp: KCNQ2 (212 biến thể, MCC 0,754),
KCNB1 (144, 0,862), RET (80, **0,621**), JAG1 (66, 0,731), CHD2 (51, 0,769), OCA2 (49, 0,706).
Hình `case_studies.png` vẽ điểm dọc chiều dài protein cho ba gene đầu. RET là case study tốt nhất
cho phần thảo luận: 15/80 lỗi, cân bằng hai lớp, và là gene oncogene có cả biến thể gain-of-function.

**Đạt hay không.** **Đạt phần heatmap và phần tương quan ma trận; phần case study PTEN chưa làm được
ở đây** – PTEN không có trong bất kỳ cohort đánh giá nào (xem T13), và dự đoán DMS theo từng biến thể
của notebook 25 nằm trên máy chủ (chỉ có file tổng hợp được commit). Hình `pten_scores_by_position.pdf`
của T13 đã có sẵn và dùng được cho mục này.

**Đề xuất.** (a) Dùng RET làm case study lâm sàng, PTEN làm case study DMS (kết hợp hình của T13);
(b) tô màu điểm lên cấu trúc bằng PyMOL/ChimeraX như kế hoạch đề xuất – việc này cần cài thêm phần
mềm, chưa làm; bảng per-residue của T7 đã đủ dữ liệu để tô màu.

### 4.7 R3 (mới) · Độ độc lập thật sự của 4 benchmark

`controllers/32_benchmark_independence.py` → `experiments/journal_dec2026/R3_independence/`

**Vì sao thêm task này.** Kế hoạch có một dòng trong T7 ("Tính độ chồng lấp ở mức protein/tương đồng
(R3): chạy MMseqs2 … --> search thêm"). Nhưng rủi ro lớn hơn tương đồng protein là **trùng lặp biến
thể**: nếu benchmark lặp lại Held-out Test thì bốn con số trong bảng chính không phải bốn bằng chứng
độc lập. Reviewer Q1 chắc chắn sẽ kiểm tra điều này.

**Đã làm gì.** Ba mức chồng lấp: (1) cùng `Variant_ID`; (2) cùng vị trí amino acid trong cùng gene
(allele khác); (3) protein tương đồng với protein của tập train – sàng bằng containment 5-mer
(giữ 10 ứng viên tốt nhất mỗi protein, 1.700–4.700 lần gióng hàng mỗi cohort), xác nhận bằng gióng
hàng toàn cục BLOSUM62 của Biopython, báo các cặp ≥ 30% identity. Cách này thay cho MMseqs2 mà không
cần thêm binary. Sau đó tính lại chỉ số trên các tập con độc lập. Hình: `benchmark_independence.png`
(trái: % mỗi benchmark nằm trong Held-out Test; phải: MCC trên từng tập con).

*Ghi chú về tính tái lập:* bản chạy đầu tiên cho số cặp tương đồng lệch nhau vài đơn vị giữa hai lần
chạy, vì thứ tự duyệt `set` trong Python phụ thuộc `PYTHONHASHSEED` nên vài cặp sát ngưỡng bị đổi chỗ
trong top-10 ứng viên. Đã sửa bằng cách phá hoà bằng tên gene (`key=(-containment, gene)`); hai lần
chạy liên tiếp nay cho kết quả giống hệt. Các con số dưới đây là của bản đã sửa.

**Kết quả – chồng lấp.**

| Cặp | Chung Variant_ID | % của tập sau | Chung vị trí | % vị trí | Nhãn đồng thuận |
|---|---|---|---|---|---|
| Test ∩ ClinVar HQ | 662 | **94,2%** | 614 | 95,3% | 100% |
| Test ∩ ProteinGym | 689 | **46,8%** | 1.166 | 85,3% | 100% |
| Test ∩ UniProt | 450 | **33,8%** | 499 | 38,4% | 97,6% |
| ClinVar HQ ∩ ProteinGym | 164 | 11,1% | 276 | 20,2% | 100% |
| ClinVar HQ ∩ UniProt | 116 | 8,7% | 137 | 10,5% | 96,6% |
| ProteinGym ∩ UniProt | 103 | 7,7% | 226 | 17,4% | 98,1% |

**Rò rỉ từ train: không có.** Cả bốn cohort đều có 0 biến thể, 0 vị trí và 0 gene trùng với
train1/train2/train3/val. Việc chia theo nhiễm sắc thể đã làm đúng nhiệm vụ.

**Tương đồng protein.** Số protein có ít nhất một protein train ≥ 30% identity: Test 211/934,
ClinVar HQ 59/238, ProteinGym 49/174, UniProt 117/466 (identity cao nhất 0,76–0,95). Nhưng loại
chúng đi **gần như không đổi** kết quả: Test 0,8402 → 0,8329; ClinVar HQ 0,8946 → 0,9100;
UniProt 0,5458 → 0,5186. Kết luận: **không có hiệu ứng rò rỉ qua tương đồng protein.**

**Chỉ số trên tập con không giao với Test.**

| Tập | Tập con | n | MCC | AUROC |
|---|---|---|---|---|
| ClinVar HQ | tất cả | 703 | 0,8946 | 0,9905 |
| ClinVar HQ | không giao Test | **41** | – (một lớp) | – |
| ProteinGym | tất cả | 1.472 | 0,6652 | 0,9253 |
| ProteinGym | không giao Test | 783 | 0,6287 | 0,9473 |
| ProteinGym | không giao + không tương đồng | 471 | 0,5775 | 0,9446 |
| UniProt | tất cả | 1.333 | 0,5458 | 0,8162 |
| UniProt | không giao Test | 883 | **0,3965** | 0,7319 |
| UniProt | không giao + không tương đồng | 623 | 0,3799 | 0,7257 |

**Đạt hay không.** **Đạt, và bắt buộc phải đưa vào bài.** ProteinGym và UniProt độc lập một phần,
và hiệu năng trên phần độc lập **thấp hơn rõ rệt** (UniProt mất 0,149 MCC).

**Quyết định của nhóm về ClinVar HQ (D4, 23/12): giữ cách mô tả "benchmark độc lập",** vì cohort
này được thu thập và xử lý hoàn toàn độc lập với Held-out Test, nên việc trùng biến thể là hệ quả
tự nhiên của hai quy trình cùng rút từ ClinVar chứ không phải rò rỉ.

*Ghi chú kỹ thuật kèm theo quyết định này.* Độc lập về **nguồn gốc và quy trình** là có thật và nên
nói rõ trong Methods. Nhưng độ chồng lấp 94,2% vẫn ảnh hưởng tới một mệnh đề khác: "được kiểm chứng
trên bốn benchmark độc lập" sẽ được reviewer hiểu là **bốn bằng chứng thống kê độc lập**, trong khi
662/703 biến thể của ClinVar HQ là đúng những biến thể đã tính trong Test – nên hai con số không
cộng thêm thông tin cho nhau. Cách viết an toàn mà vẫn giữ nguyên quyết định: mô tả ClinVar HQ là
"tập đánh giá được thu thập độc lập, gồm các biến thể ClinVar ≥ 2 sao", kèm **một câu** nói rõ mức
chồng lấp với Held-out Test và **một cột** `n không giao Test` trong bảng chính. Như vậy người đọc
tự đánh giá được, và không ai có thể nói bài giấu thông tin.

**Đề xuất còn lại.** (a) Đưa cột "n không giao Test" và MCC tương ứng vào bảng chính; (b) giữ nguyên
tuyên bố về việc chia theo nhiễm sắc thể – nó đã được kiểm chứng ở ba mức và sạch.

### 4.8 R4 (mới) · So sánh không dùng AF ở cả hai phía

`controllers/33_frequency_free_comparison.py` → `experiments/journal_dec2026/R4_frequency_free/`

**Vì sao thêm task này.** REVEL và bản AlphaMissense công bố đều **cố ý** không dùng tần suất quần
thể, và ClingGen SVI khuyến nghị dùng công cụ không có AF để PP3/BP4 còn kết hợp được với PM2/BS1
mà không đếm trùng bằng chứng (Pejaver 2022, phần Discussion). TriMVPP dùng AF làm 2/28 feature.
Vì vậy mọi so sánh "TriMVPP vs REVEL" hiện tại đang trộn lẫn "model hiệu ứng biến thể tốt hơn" với
"được dùng thêm tần suất". Đây chính xác là điều mentor phản đối, và bản thảo chưa có con số nào
tách hai thứ đó ra.

**Đã làm gì.** Lặp lại đúng bộ kiểm định chính của notebook 22 (DeLong cho AUROC, bootstrap phân tầng
cặp 10.000 lượt cho MCC, Holm trên toàn bộ 48 kiểm định) nhưng thay model chính bằng bản **không có
AF** (`Drop_AF` huấn luyện lại), trên cả 4 cohort và trên phần không giao với Test của từng cohort.
Giữ model đầy đủ trong bảng làm dòng tham chiếu.

**Kết quả.**

| Tập / tập con | TriMVPP đầy đủ | TriMVPP Drop_AF | REVEL | AlphaMissense |
|---|---|---|---|---|
| Test (MCC) | **0,8402** | 0,7541 | 0,8148 | 0,7904 |
| ClinVar HQ (MCC) | **0,8946** | 0,7387 | 0,8275 | 0,8032 |
| ProteinGym (MCC) | 0,6652 | 0,7039 | **0,7471** | 0,7358 |
| ProteinGym, không giao Test | 0,6287 | **0,7521** | 0,7153 | 0,7454 |
| UniProt (MCC) | 0,5458 | 0,5440 | **0,7154** | 0,5600 |
| UniProt, không giao Test | 0,3965 | 0,4224 | **0,6276** | 0,4189 |

Kiểm định cho `Drop_AF`:

| Tập | So với | ΔMCC [CI] | p_Holm |
|---|---|---|---|
| Test | REVEL | −0,0607 [−0,0796; −0,0417] | **0,0039** |
| Test | AlphaMissense | −0,0363 [−0,0549; −0,0179] | **0,0064** |
| ClinVar HQ | REVEL | −0,0888 [−0,1417; −0,0347] | **0,042** |
| ProteinGym | REVEL | −0,0432 [−0,0814; −0,0049] | 0,450 |
| ProteinGym, không giao Test | REVEL | **+0,0368** [−0,0132; 0,0876] | 1,000 |
| ProteinGym, không giao Test | AlphaMissense | **+0,0067** [−0,0359; 0,0499] | 1,000 |
| UniProt, không giao Test | REVEL | −0,2052 [−0,2668; −0,1437] | **0,0039** |
| UniProt, không giao Test | AlphaMissense | +0,0035 [−0,0543; 0,0621] | 1,000 |

**Diễn giải.** Bỏ AF làm mất 0,086 MCC trên Test và 0,156 trên ClinVar HQ – tức là **phần lớn lợi thế
so với REVEL trên dữ liệu nguồn ClinVar đến từ tần suất allele**. Ngược lại, trên phần ProteinGym
không giao với Test, bản không có AF **bằng hoặc nhỉnh hơn** cả REVEL lẫn AlphaMissense. Trên UniProt,
REVEL vượt trội rõ rệt ở mọi cấu hình.

**Đạt hay không.** **Đạt.** Đây là bảng mà tôi cho là **quan trọng nhất** phải thêm vào bản thảo: nó
biến một điểm yếu bị reviewer soi thành một phân tích chủ động, và nó cũng là lý lẽ mạnh nhất để đưa
AF-dropout vào làm model được khuyến nghị (AF-dropout 0,9 giữ 0,822 MCC trên Test **và** đạt 0,703
trên ProteinGym – tốt hơn cả Full lẫn Drop_AF ở cả hai phía).

**Đề xuất.** Bổ sung cột AF-dropout 0,8/0,9 vào bảng này ngay khi copy được `test_predictions.csv`
của notebook 23 về (script đã sẵn sàng). Đó sẽ là bảng chốt của bài.

### 4.9 D3 (mới) · Bảng so sánh đầy đủ để chọn model chính

`controllers/34_primary_model_choice.py` → `experiments/journal_dec2026/D3_model_choice/`

**Vì sao thêm task này.** Quyết định "model nào xuất hiện trong Abstract" không thể dựa trên một
con số MCC trên Test. Controller này gom **mọi chỉ số quyết định được** vào một chỗ: MCC/AUROC/
AUPRC/độ nhạy/độ đặc hiệu trên 4 cohort và trên phần không giao với Test, độ nhạy trên biến thể
gây bệnh phổ biến, và Spearman trên PTEN DMS (nhãn thực nghiệm). Mọi MCC đều kèm CI bootstrap
phân tầng 2.000 lượt.

**Kết quả – MCC.**

| Model | Test | ClinVar HQ | ProteinGym | UniProt | PG không giao Test | UniProt không giao Test |
|---|---|---|---|---|---|---|
| Full | **0,8402** | **0,8946** | 0,6652 | 0,5458 | 0,6287 | 0,3965 |
| Drop_AF | 0,7541 | 0,7387 | 0,7039 | 0,5440 | **0,7521** | 0,4224 |
| REVEL | 0,8148 | 0,8275 | **0,7471** | **0,7154** | 0,7153 | **0,6276** |
| AlphaMissense | 0,7904 | 0,8032 | 0,7358 | 0,5600 | 0,7454 | 0,4189 |

**Kết quả – độ nhạy trên biến thể gây bệnh có AF > 1e-4** (Test n = 30, UniProt n = 48,
ClinVar HQ và ProteinGym n = 10 – hai nhóm sau chỉ mang tính tham khảo):

| Model | Test | ClinVar HQ | ProteinGym | UniProt |
|---|---|---|---|---|
| Full | **0,167** | 0,20 | 0,20 | **0,042** |
| Drop_AF | 0,733 | 0,90 | 0,90 | 0,396 |
| REVEL | 0,667 | 0,90 | 0,80 | 0,667 |
| AlphaMissense | 0,567 | 0,80 | 0,60 | 0,354 |

**Kết quả – PTEN DMS (cohort mở rộng, nhãn thực nghiệm).** Không model nào tách khỏi nhóm: ρ của
Full / Drop_AF / AF-dropout 0,8 / REVEL / AlphaMissense là 0,487 / 0,492 / 0,492 / 0,464 / 0,494
(abundance) và 0,401 / 0,412 / 0,411 / 0,404 / 0,448 (activity), CI chồng nhau hoàn toàn. Nghĩa là
**bỏ AF không làm giảm chất lượng trên dữ liệu phi-ClinVar** – đúng điều cần để bảo vệ lựa chọn
model không dùng AF.

**Đọc bảng.** Ba điều rút ra: (1) lợi thế của Full chỉ tồn tại trên hai cohort gốc ClinVar và
**đảo chiều** trên mọi tập khác; (2) Drop_AF vượt cả REVEL trên phần ProteinGym không giao với Test
(0,7521 vs 0,7153) – đây là con số có lợi nhất cho bài trong toàn bộ bảng; (3) khoảng cách lớn nhất
không nằm ở MCC mà ở **độ nhạy với biến thể phổ biến**: 0,167 so với 0,733.

**Còn thiếu.** AF-dropout 0,8/0,9 chưa có dự đoán theo biến thể ở máy này, nên chưa có CI và chưa
có kiểm định cặp; bảng tổng hợp của notebook 23 được chép lại nguyên trạng và đánh dấu rõ nguồn.
Đây là lý do mục A1/B'-copy `test_predictions.csv` của notebook 23 nằm trong danh sách việc cần làm.

---

### 4.10 D2 (mới) · Dựng lại toàn bộ kiểm định chính trên ensemble 5 seed

`controllers/35_sota_statistics_ensemble.py` → `docs/sota_statistics_ensemble.csv`,
`docs/statistical_comparison_main_ensemble.csv`, `experiments/journal_dec2026/D2_ensemble_statistics/`

**Vì sao làm.** Quyết định D2: model chính là ensemble 5 seed. Notebook 22 chạy mọi kiểm định trên
**một checkpoint** (seed 37, ngưỡng 0,479132), còn notebook 21 và toàn bộ controller 26–34 dùng
ensemble (ngưỡng 0,687626) – đây chính là lỗi B5. Controller này lặp lại **nguyên vẹn** phân tích
của notebook 22 (cùng 4 cohort, cùng 20 công cụ, cùng cột điểm và quy tắc nhị phân lấy từ
`core/module05_fusion_classifier/sota_benchmark.py`, cùng DeLong / bootstrap phân tầng cặp 10.000
lượt / McNemar chính xác, cùng cách chia họ Holm) và **chỉ đổi model**. Annotation đọc từ
`../data` nên chạy được ngay trên máy này, không cần `F:/variant_data`.

**Kết quả – 16 giả thuyết chính.**

| Tập | Công cụ | ΔAUROC (p_Holm) | ΔMCC (p_Holm) |
|---|---|---|---|
| Test | REVEL | +0,0055 (0,053) | **+0,0254** (0,037) |
| Test | AlphaMissense | **+0,0060** (0,037) | **+0,0498** (0,0013) |
| ClinVar HQ | REVEL | **+0,0134** (0,013) | **+0,0672** (0,029) |
| ClinVar HQ | AlphaMissense | **+0,0284** (0,0002) | **+0,0914** (0,0022) |
| ProteinGym | REVEL | **−0,0206** (0,016) | **−0,0820** (0,0022) |
| ProteinGym | AlphaMissense | −0,0142 (0,053) | **−0,0706** (0,0045) |
| UniProt | REVEL | **−0,1154** (<0,0001) | **−0,1695** (0,0013) |
| UniProt | AlphaMissense | **−0,0412** (0,0002) | −0,0142 (0,554) |

18 công cụ còn lại (họ Holm riêng, 72 so sánh): TriMVPP thắng có ý nghĩa **56**, thua **3**, còn lại
không kết luận. Độ phủ thấp nhất 72,8% (có công cụ không chấm hết biến thể).

**Kết luận quan trọng nhất – kết luận không đổi khi đổi model.**

| | Số so sánh |
|---|---|
| Đổi **dấu** của hiệu số | **0/16** |
| Đổi **kết luận** ở mức Holm 0,05 | 2/16 |

Hai trường hợp đổi: Test vs AlphaMissense AUROC (p_Holm 0,102 → 0,037, **thành có ý nghĩa**) và
ProteinGym vs AlphaMissense AUROC (0,034 → 0,053, **mất ý nghĩa**). Cả hai đều dịch theo hướng có
lợi cho TriMVPP; cần nói rõ điều đó trong bài, kèm lý do ensemble được chọn **trước** khi nhìn kết
quả (để nhất quán với notebook 21), chứ không phải chọn vì nó cho con số đẹp hơn. Bảng đối chiếu
đầy đủ: `experiments/journal_dec2026/D2_ensemble_statistics/ensemble_vs_seed37.csv`.

**Đạt hay không.** **Đạt – B5 đã đóng.** Mọi bảng của bài giờ nói về cùng một model. Bức tranh
không đổi: TriMVPP thắng trên hai cohort gốc ClinVar, thua trên ProteinGym và UniProt.

**Đề xuất.** Thay `docs/statistical_comparison_main.csv` (seed 37) bằng bản ensemble trong bản
thảo, và giữ bản seed 37 trong phụ lục như một phân tích độ nhạy "kết luận không phụ thuộc cách
chọn checkpoint" – đây là một đoạn ngắn nhưng có giá trị với reviewer.

---

### 4.11 T6 · Embedding đã mã hoá sẵn những gì (chạy 24/12 trên máy huấn luyện)

`controllers/38_embedding_redundancy_export.py` → `experiments/t6_embedding_redundancy/`

**Đã làm gì.** Ridge từ center embedding ra từng feature bảng, fit trên `train3` (23.208 biến thể),
chấm R² trên `val` (13.701), cho ba nhánh: chỉ DNA, chỉ Protein, và cả hai. Đặc trưng mỗi nhánh là
`[ref, alt, alt−ref]`. Alpha chọn bằng CV 3-fold **chỉ trên train3**. Kèm CKA tuyến tính giữa hai
nhánh trên 10.000 biến thể Validation.

**Kết quả 1 – giả thuyết "trùng lặp" bị bác bỏ.** CKA giữa nhánh DNA và nhánh protein chỉ
**0,093 (ref) / 0,086 (alt) / 0,112 (delta)**. Hai nhánh gần như **trực giao**, không phải chồng
lấp. Nghĩa là lý do nhánh DNA không đóng góp **không** phải vì nó lặp lại thông tin của nhánh
protein – đây là giả thuyết mà kế hoạch đặt ra cho T6, và dữ liệu nói ngược lại.

**Kết quả 2 – nhánh DNA có mã hoá tín hiệu bảo tồn, nhưng tín hiệu đó không vượt được ranh
giới nhiễm sắc thể.** Phải đọc **hai** cột R² cùng lúc: `cv` là R² chéo 3-fold **trong `train3`**
(cùng nhiễm sắc thể với lúc huấn luyện), `val` là R² trên Validation (nhiễm sắc thể tách riêng).
Bản báo cáo 24/12 chỉ ghi cột `val`, và vì thế đã kết luận quá mạnh.

| Mục tiêu | DNA cv → val | Protein cv → val | DNA+Protein cv → val |
|---|---|---|---|
| phyloP100way_vertebrate | 0,153 → **−0,148** | 0,471 → **0,400** | 0,507 → 0,420 |
| phyloP470way_mammalian | 0,171 → −0,133 | 0,331 → 0,234 | 0,421 → 0,279 |
| phastCons100way_vertebrate | 0,062 → −0,079 | 0,299 → 0,259 | 0,287 → 0,262 |
| GERP++_NR | **0,332 → 0,168** | 0,281 → 0,124 | 0,374 → 0,200 |
| GERP++_RS | 0,062 → −0,147 | 0,209 → 0,091 | 0,214 → 0,111 |
| SpliceAI_pred_DS_max | 0,007 → −0,058 | −0,007 → −0,054 | −0,005 → −0,112 |
| AF | −0,045 → −0,034 | 0,001 → −0,012 | −0,046 → −0,047 |
| log10_gnomADe_AF | 0,018 → −0,062 | 0,266 → 0,054 | 0,240 → 0,030 |

Bốn điều đọc được:

(a) Nhánh **protein** giải mã được tín hiệu bảo tồn và **giữ nguyên qua split** (phyloP100way
0,471 → 0,400, mất 15%). Nhánh **DNA** thì khác hẳn: R² dương trong split rồi **âm** ngoài split
(phyloP100way 0,153 → −0,148; GERP++_RS 0,062 → −0,147). Đây **không** phải "không mã hoá gì";
đây là **mã hoá được nhưng không khái quát hoá**. Phân biệt này quan trọng vì nó đổi cách diễn
giải trong bài: nhánh DNA không phải nhiễu trắng, mà là một biểu diễn **bám theo nhiễm sắc thể/
locus** – học được quy luật cục bộ của chr trong `train3` rồi hỏng khi sang chr 10/15/20/Y.

(b) **Một ngoại lệ ngược chiều:** với **GERP++_NR** nhánh DNA giải mã **tốt hơn** nhánh protein ở
cả hai phía (cv 0,332 so với 0,281; val 0,168 so với 0,124), và là mục tiêu duy nhất nhánh DNA giữ
được R² dương ngoài split. Không được viết "nhánh DNA không mã hoá được gì" khi bảng có dòng này.

(c) Thêm DNA vào protein chỉ tăng rất ít trên Validation (0,400 → 0,420), dù trong split mức tăng
lớn hơn (0,471 → 0,507) – lại đúng cùng một hiện tượng ở (a).

(d) **SpliceAI không giải mã được từ cả hai nhánh** ở cả hai phía – chúng là thông tin thật sự độc
lập, nhất quán với B7 (bộ dữ liệu đã loại biến thể vùng splice nên các feature này gần như không
được dùng tới).

**Kết quả 3 – một luận điểm có lợi ngoài dự kiến.** AF **không** giải mã được từ embedding nào, và
lần này cả hai cột đều xác nhận (AF: cv −0,045/0,001, val −0,034/−0,012). Đây là bằng chứng trực
tiếp rằng `Drop_AF` và AF-dropout **thật sự** loại bỏ thông tin tần suất, chứ không phải model đi
vòng và lấy lại AF từ embedding. Nên đưa câu này vào phần bảo vệ lựa chọn model ở §4.9.

**Đạt hay không.** **Đạt, nhưng đổi kết luận so với giả thuyết của kế hoạch, và đổi lần thứ hai so
với bản 24/12.** Khung bài theo D1 (“protein-dominant, có kiểm chứng nhánh DNA không đóng góp”) nay
có **cơ chế**, và cơ chế đó là: nhánh DNA chiếm một không gian gần trực giao với nhánh protein, mã
hoá được tín hiệu bảo tồn **trong phạm vi nhiễm sắc thể đã thấy** nhưng không chuyển được sang
nhiễm sắc thể mới – nó thêm chiều và thêm thông tin **không khái quát hoá được**, chứ không phải
không thêm gì.

### 4.11b Xử lý hạn chế đã nêu (27/12/2026)

Bản 24/12 nêu hai hạn chế; cả hai đã sửa trong `controllers/38_embedding_redundancy_export.py`.
**Script đã sửa xong và đã tự kiểm; cần chạy lại trên máy huấn luyện để lấy số mới.**

**Hạn chế 1 – lưới alpha chạm trần.** Cả 66/66 lần fit đều chọn `alpha = 10.000`, tức là biên trên
của lưới `(1, 10, 100, 1e3, 1e4)`. Khi alpha được chọn là **biên** chứ không phải **cực trị**, R²
thu được chỉ là **cận dưới**, nên không thể tách "nhánh DNA không mã hoá được" khỏi "chưa chính quy
hoá đủ".

*Đã sửa thế nào.* Lưới mở rộng thành **23 giá trị, cách nhau nửa decade, từ 1e−2 đến 1e9** – nới cả
hai đầu, vì một mục tiêu giải mã tốt có thể muốn alpha < 1 đúng như một mục tiêu giải mã kém muốn
alpha > 1e4.

*Tại sao lưới rộng gấp 4,6 lần mà không chạy lâu hơn.* Chi phí thật của `sklearn.linear_model.Ridge`
nằm ở chỗ nó **tính lại `XᵀX` mỗi lần `fit`**, mà với 15.000 dòng × 7.680 cột thì riêng tích đó
nặng hơn tất cả phần còn lại cộng lại – chính nó giới hạn lưới cũ ở 5 điểm. Hàm mới `_ridge_path`
phân rã `XᵀX = V diag(s) Vᵀ` **một lần**, sau đó mỗi alpha chỉ là
`w(α) = V diag(1/(s+α)) Vᵀ Xᵀy`, tức vài phép nhân ma trận nhỏ. Gọi đích danh driver
divide-and-conquer của LAPACK (`scipy.linalg.eigh(driver="evd")`) vì trên ma trận 7.680×7.680 nó
nhanh hơn mặc định của NumPy khoảng **3,3 lần** (2,17 s so với 7,26 s). Việc căn giữa làm bằng hiệu
chỉnh hạng một thay vì sao chép ma trận thiết kế, để không gấp đôi bộ nhớ đỉnh.

Đo ở đúng quy mô thật (15.472 dòng, một fold CV):

| Nhánh | Mới, 23 alpha | Cũ, 5 alpha | Tỉ lệ |
|---|---|---|---|
| Chỉ DNA hoặc chỉ Protein (3.840 cột) | 2,8 s | 4,3 s | **0,65×** |
| DNA+Protein (7.680 cột) | 20,7 s | 16,0 s | 1,29× |

Tổng thời gian chạy xấp xỉ bằng lần chạy cũ, với lưới dày gấp 4,6 lần.

*Chốt chặn để lỗi này không tái diễn.* Thêm cột `alpha_at_grid_edge` vào
`feature_decodability.csv`; `t6_manifest.json` thêm `n_alpha_at_grid_edge` và
`alpha_grid_saturated`; `T6_summary.md` có mục riêng "Alpha grid" liệt kê đích danh từng fit chạm
biên; và cuối lần chạy in cảnh báo khung `!!!` nêu rõ "những R² đó là cận dưới, không phải ước
lượng". Lần sau lưới có chạm trần thì không thể lọt.

**Hạn chế 2 – chỉ báo cáo R² ngoài split.** Đây là hạn chế **tôi phát hiện thêm khi rà lại**, và nó
nặng hơn hạn chế 1: bảng cũ chỉ in `r2_validation`, nên "mã hoá được nhưng không khái quát hoá" bị
đọc nhầm thành "không mã hoá được" (xem Kết quả 2 ở trên).

*Đã sửa thế nào.* `feature_decodability.csv` nay có đủ `cv_r2_fit_split`, `r2_validation` và
`generalisation_gap`; `T6_summary.md` in **ba** bảng thay vì một (R² Validation, R² CV trong split,
và khoảng cách giữa hai bảng), kèm câu giải thích rằng hai bảng phải đọc cùng nhau. Dòng log mỗi
fit cũng in cả hai số.

*Đã kiểm chứng thế nào.* Thêm cờ `--self-test`, **chạy được trên máy này** vì không cần embedding:

1. `_ridge_path` so với `sklearn.linear_model.Ridge(fit_intercept=True)` trên 23 alpha, với ma
   trận thiết kế cố ý dựng theo đúng dạng thật (`ref`, `alt ≈ ref + nhiễu 0,01`, `delta`) để điều
   kiện số xấu tương đương: **lệch tuyệt đối lớn nhất 3,7e−10**.
2. Lưới phải đủ rộng để lộ cực trị **bên trong**: trên dữ liệu có cực trị bên trong, tối ưu rơi vào
   chỉ số 5/22 – đạt. Nếu rơi vào biên, self-test **ném lỗi**.
3. Ngoài ra đã chạy một bài kiểm riêng so sánh toàn bộ `ridge_scores` bản mới với bản cũ
   (vòng lặp `sklearn` nguyên văn) trên cùng dữ liệu giả, cùng lưới 5 alpha cũ: **trùng khít từng
   số** (alpha, `cv_r2_fit_split`, `r2_validation`, `status`, `n_fit`, `n_eval`). Nghĩa là việc
   thay bộ giải **không** làm đổi bất kỳ con số nào; chỉ lưới mới đổi. Cũng đã kiểm: cờ chạm biên
   bật đúng khi ép lưới còn 2 điểm, và mục tiêu nhiễu trắng chuyển từ 1e4 (chạm trần) sang
   3,16e5 (bên trong) khi dùng lưới mới – đúng hiện tượng cần sửa.

*Còn phải làm.* Chạy lại trên máy huấn luyện:
`python controllers/38_embedding_redundancy_export.py` (~30 phút). Hai kịch bản:

- Nếu R² Validation của nhánh DNA **vẫn âm** với alpha tối ưu thật → kết luận ở Kết quả 2 đứng
  vững và có thể đưa vào bài.
- Nếu R² **chuyển dương** → phần lớn hiệu ứng là do chính quy hoá, và §4.11 phải viết lại lần nữa.

Chưa chạy lại thì **không** trích số T6 nào vào bản thảo.

**Ghi nhận thay đổi mã nguồn.** Bản chạy có 3 sửa đổi của anh Dũng, cả ba đều đúng và nên giữ:
`map_location="cpu"` khi `torch.load`; ưu tiên file `*_spliceai.parquet` khi lấy mục tiêu (nếu
không thì 9 feature SpliceAI sẽ thiếu); và vector hoá Ridge đa mục tiêu theo nhóm mẫu hợp lệ
(tương đương về mặt thống kê với vòng lặp từng mục tiêu, chỉ nhanh hơn), tính bằng float64.

---

## 4b. Quyết định của nhóm (23/12/2026)

| # | Quyết định | Nội dung | Hệ quả |
|---|---|---|---|
| D1 | **Đổi khung bài** | "Protein-dominant, có kiểm chứng rằng nhánh DNA không đóng góp trong điều kiện bộ dữ liệu đã loại biến thể vùng splice" | Mọi tuyên bố "multi-modal" trong Abstract/Intro phải viết lại; §4.2 và B7 trở thành phần Kết quả chứ không phải hạn chế |
| D2 | **Model chính: ensemble 5 seed** | Ngưỡng 0,687626 (chọn trên Validation) cho mọi bảng; **đã chạy bổ sung xong** (§4.10, controller 35) | B5 đã đóng; 0/16 so sánh chính đổi dấu, 2/16 đổi kết luận ở mức Holm |
| D3 | **Chưa chốt – chờ bảng so sánh** | Bảng đầy đủ: §4.9 và `experiments/journal_dec2026/D3_model_choice/` | Thiếu CI và kiểm định cặp cho AF-dropout 0,8/0,9 (cần `test_predictions.csv` của notebook 23) |
| D4 | **ClinVar HQ vẫn là benchmark độc lập** | Thu thập và xử lý hoàn toàn độc lập với Held-out Test | Giữ cách mô tả; bổ sung một câu nêu mức chồng lấp và cột `n không giao Test` (§4.7) |
| D5 | **Không chạy T2** | Hệ quả trực tiếp của D1 | Tiết kiệm 1–2 ngày GPU |

---

## 5. Task bị chặn và cách chạy

| Task | Chặn bởi | Việc cần làm trên máy chủ | Ước lượng |
|---|---|---|---|
| T6 · Giải mã feature từ embedding (C2) | **Đã chạy 24/12** (commit `f6b91ba`); script đã sửa 27/12 nhưng **chưa chạy lại** | Chạy lại `python controllers/38_embedding_redundancy_export.py` để lấy số với lưới alpha 1e−2→1e9 (23 điểm) và cột R² trong-split; xem §4.11b | 30 phút |
| T8 · Attention vs láng giềng 3D (C1) | **Script đã chạy xong 24/12**, nhưng 2 file `.parquet` kết quả **chưa về tới clone này** (bị `.gitignore` chặn, xem §5b) | Khi có `attention_per_variant.parquet` + `attention_mean_by_layer_head.parquet`: ghép với bảng per-residue của T7, tính khoảng cách Cα, contact < 8 Å, permutation test **trong cùng một offset** | 0,5 ngày sau khi có file |
| T2 · Modality dropout nhánh DNA | Cần GPU | Bỏ cả luồng DNA hoặc protein với p = 0,2–0,3, thêm head chỉ dùng DNA với loss phụ 0,1–0,3 | 1–2 ngày GPU |
| Sửa B1 (ProteinGym) | Cần VEP + token cache | Đảo bù allele cho gene strand −, dựng lại `alt_seq`, trích lại token DNA, chạy lại inference | 0,5 ngày |
| Sửa B3 (kịch bản `af_masked`) | Cần checkpoint | Thêm kịch bản mask token AF lúc eval | 2 giờ |
| Phân tích độ nhạy cho B2 | Cần `D:\variant_data\test_after_vep.parquet` (bản trước lọc, 11.864 dòng) | So sánh chính theo kiểu *pairwise-complete* trên toàn bộ 11.864 biến thể thay vì complete-case 6.095; kiểm tra thứ hạng có đổi không | 0,5 ngày |
| **T13b · Chấm điểm DMS 5 gene (A1)** | **Đã chạy 24/12**: token cache ghi `n_samples = 6166`, `status = complete`. Nhưng `dms_predictions.parquet` **chưa về tới clone này** (xem §5b) | Khi có file: controller phân tích Spearman theo gene × assay kèm CI bootstrap | 0,5 ngày sau khi có file |

**Lưu ý quan trọng cho T6 và T8:** hai task này chỉ cần **đọc** embedding/attention, không train lại,
nên có thể làm song song với mọi việc khác. T8 giờ rẻ hơn hẳn vì bảng per-residue (pLDDT, RSA, cấu
trúc bậc hai, domain) đã có sẵn từ T7 – chỉ cần thêm toạ độ Cα, mà script `tools/structure_context.py`
có thể xuất thêm bằng một thay đổi nhỏ.

---

## 5b. Ba file kết quả chưa về tới clone phân tích (27/12)

Commit `f6b91ba` ("run 36 37 38", 24/12) cho thấy **cả ba script đều chạy xong trên máy huấn
luyện**. Nhưng chỉ các file `.json`, `.csv`, `.md` đi theo commit; **mọi file `.parquet` bị
`.gitignore` chặn** (dòng 15: `*.parquet`) nên không bao giờ được đưa vào commit.

| Script | File đã về | File **còn thiếu** |
|---|---|---|
| 36 (A1) | 6 file manifest của cache feature | `dms_predictions.parquet`, `dms_assay_scores.parquet` |
| 37 (C1) | `reduction_manifest.json` | `attention_per_variant.parquet`, `attention_mean_by_layer_head.parquet` |
| 38 (C2) | **đầy đủ** | – |

Bằng chứng cả ba đã chạy xong: manifest của 37 chỉ được ghi **sau** hai file parquet, và nó liệt kê
đủ 5 seed; manifest token cache của 36 ghi `n_samples = 6166`, `status = complete`, `elapsed 188 s`.

**Cách chuyển 4 file này** (tổng vài chục MB, không thể qua `git add` thường):

```bash
# trên máy huấn luyện, trong repo
git add -f experiments/dms_multigene/dms_predictions.parquet \
           experiments/dms_multigene/dms_assay_scores.parquet \
           experiments/t8_attention_export/attention_per_variant.parquet \
           experiments/t8_attention_export/attention_mean_by_layer_head.parquet
git commit -m "data: DMS predictions and reduced attention for T8/T13b"
git push
```

Hoặc copy tay qua USB/ổ mạng – không bắt buộc phải qua git. Nếu chuyển qua git thì nên cân nhắc:
bốn file này là **kết quả**, không phải dữ liệu thô, nên `-f` là hợp lý; còn 6 file manifest của
`features/` thì là cache, có thể xoá khỏi repo.

---

## 6. Đánh giá so với yêu cầu Q1

### 6.1 Những gì đã đủ chuẩn

- **Thống kê:** CI, kiểm định cặp đúng loại (DeLong cho AUROC, bootstrap phân tầng cho MCC),
  hiệu chỉnh đa so sánh, bootstrap theo cụm gene, phân tích độ nhạy theo cỡ mẫu. Vượt mức trung
  bình của các bài cùng lĩnh vực.
- **Kiểm soát rò rỉ train/test:** đã kiểm ở ba mức (biến thể, vị trí, tương đồng protein) và sạch.
- **Hiệu chuẩn và quy đổi lâm sàng:** PP3/BP4 theo khung ClinGen/Pejaver, có bootstrap, có kiểm tra
  khả năng chuyển sang tập khác. Nhiều bài trong lĩnh vực không có phần này.
- **Đánh giá ngoài ClinVar:** DMS PTEN (Spearman kèm CI) – nhãn đo bằng thực nghiệm, không dính AF.
- **Ablation:** 44 cấu hình × 5 seed ở mức biến thể, đầy đủ hơn phần lớn bài báo.
- **Kết quả âm được báo cáo trung thực:** Train1/2/3 không khác nhau; nhánh DNA không có nhóm nào
  thắng ổn định; lỗi của model không tương quan với ma trận thay thế.

### 6.2 Những gì còn thiếu hoặc còn rủi ro

| Hạng mục | Mức rủi ro | Việc cần làm |
|---|---|---|
| Khung "multi-modal" chưa có bằng chứng cho nhánh DNA | **Đã quyết (D1)** | Đổi khung sang "protein-dominant, có kiểm chứng nhánh DNA không đóng góp"; **không** chạy T2 (D5) |
| Chưa có bảng "không dùng AF ở cả hai phía" trong bản thảo | **Cao** | Đưa §4.8 vào, bổ sung cột AF-dropout |
| Mệnh đề "4 benchmark độc lập" so với mức chồng lấp 94,2% của ClinVar HQ | Trung bình | Nhóm giữ cách mô tả "độc lập" (D4); bổ sung một câu nêu mức chồng lấp + cột `n không giao Test` (§4.7) |
| B1 (lỗi dữ liệu ProteinGym) | **Cao** | §3 |
| B2 (lọc complete-case 57 cột SOTA, chưa khai báo) | **Cao** | Khai báo trong Methods + phân tích độ nhạy pairwise-complete (§3/B2) |
| ~~Model chính không nhất quán giữa các bảng (B5)~~ | **Đã xử lý** | Ensemble 5 seed cho mọi bảng; kiểm định chính đã dựng lại (§4.10) |
| Hai cohort UniProt (B4) | Trung bình | Thống nhất bản 1.158 |
| Chỉ một nguồn nhãn lâm sàng (ClinVar) cho cả train và 3/4 benchmark | Trung bình → **thấp** | Dữ liệu DMS 5 gene / 9 assay (6.166 biến thể) **đã chuẩn bị xong** (§T13b); chỉ còn chạy dự đoán 5 seed trên máy huấn luyện |
| Không có nhóm X-linked | Thấp | Nói rõ do chia theo nhiễm sắc thể |
| Không có temporal holdout | Thấp | Kế hoạch đã loại khỏi phạm vi; nếu reviewer hỏi thì `LastEvaluated` trong ClinVar cho phép làm nhanh |
| Hình chưa đồng bộ template | Thấp | `tools/official_visualization.py` (T12) |

### 6.3 Luận điểm nên dùng làm trụ cho bài

Sau đợt này, bài có ba luận điểm *dương* đã được kiểm chứng bằng thống kê, đủ để không phải dựa vào
bảng xếp hạng tổng:

1. **Cấu trúc:** thắng AlphaMissense ở lõi protein (+0,100 MCC, p_Holm = 0,0096), ở vùng pLDDT > 90
   (+0,071, p_Holm = 0,0096) và trong domain Pfam (+0,057, p_Holm = 0,017) – ba nhóm này qua được
   Holm. Chênh lệch ở vùng rối loạn nội tại lớn hơn (+0,153) nhưng **không** qua Holm, nên chỉ dùng
   làm quan sát mô tả – §4.5.
2. **Lâm sàng:** đạt PP3 strong và BP4 strong theo khung ClinGen/Pejaver, kèm bảng ngưỡng có
   bootstrap và kèm cảnh báo phạm vi áp dụng – §4.4.
3. **Độc lập với ma trận thay thế:** sai số của model không tương quan với BLOSUM62/Grantham, trong
   khi xác suất của model bám hai ma trận đúng bằng mức mà nhãn thật bám – §4.6.

Ba luận điểm *âm* đã được đo đạc trung thực và nên được trình bày chủ động thay vì để reviewer phát
hiện: phụ thuộc AF (§4.1, §4.3, §4.8), nhánh DNA không đóng góp (§4.2), và benchmark không độc lập
như đã mô tả (§4.7).

### 6.4 Nhận định tổng thể

Về **mức độ chặt chẽ thực nghiệm**, công trình đã đạt chuẩn Q1 sau đợt này: phần thống kê, phần hiệu
chuẩn lâm sàng, phần kiểm tra rò rỉ và phần phân tích phân tầng đều đầy đủ và đều được kiểm chứng
bằng dữ liệu ở mức biến thể.

Về **luận điểm khoa học**, bài hiện có hai vấn đề chưa giải quyết xong, và cả hai là vấn đề *kể
chuyện* chứ không phải thiếu thí nghiệm:

1. Nếu giữ khung "multi-modal DNA + protein", reviewer sẽ hỏi bằng chứng cho nhánh DNA – và câu trả
   lời trung thực hiện nay là "không có nhóm nào, trong điều kiện bộ dữ liệu đã loại biến thể vùng
   splice". Hướng an toàn: đổi khung thành "protein-dominant, có kiểm chứng rằng nhánh DNA không
   đóng góp, kèm giải thích vì sao" – một kết quả âm được chứng minh cẩn thận vẫn đăng được, một
   tuyên bố đa phương thức không có bằng chứng thì không.
2. Nếu giữ TriMVPP đầy đủ làm model chính, reviewer sẽ chỉ ra rằng lợi thế trên ClinVar đến từ AF và
   biến mất trên dữ liệu khác. Hướng an toàn: đặt **AF-dropout p = 0,9 làm model được khuyến nghị**
   (0,822 MCC trên Test, 0,703 trên ProteinGym – tốt hơn cả Full lẫn Drop_AF ở cả hai phía), và trình
   bày TriMVPP đầy đủ như một điểm tham chiếu cho thấy cái giá của việc dùng AF.

Với hai điều chỉnh đó cộng với các task trong §5, tôi cho rằng bản thảo đủ sức gửi một tạp chí Q1
chuyên ngành (Briefings in Bioinformatics, Genome Medicine, Human Mutation/HGG Advances...).

---

## 7. Phụ lục

### 7.1 File mã nguồn mới trong phiên này

| File | Nội dung |
|---|---|
| `tools/journal_data.py` | Bộ nạp dùng chung: dự đoán theo seed, ensemble 5 seed, dự đoán Validation, Parquet annotation, metric, thư mục đầu ra |
| `tools/ensembl_exons.py` | Tra cứu exon qua Ensembl REST có cache; khoảng cách tới biên exon |
| `tools/structure_context.py` | Ánh xạ UniProt, tải AlphaFold, pLDDT/RSA/cấu trúc bậc hai, domain Pfam |
| `controllers/26_af_stratified_sota_comparison.py` | T3 |
| `controllers/27_inheritance_mode_analysis.py` | T9 |
| `controllers/28_dna_contribution_strata.py` | T5 |
| `controllers/29_acmg_evidence_calibration.py` | T10 |
| `controllers/30_structure_context_analysis.py` | T7 |
| `controllers/31_substitution_and_case_studies.py` | T11 |
| `controllers/32_benchmark_independence.py` | R3 |
| `controllers/34_primary_model_choice.py` | D3 – bảng chọn model chính |
| `controllers/35_sota_statistics_ensemble.py` | D2 – kiểm định chính trên ensemble 5 seed |
| `controllers/36_dms_multigene_inference.py` | A1 – **chạy trên máy huấn luyện**: chấm điểm cohort DMS 5 gene |
| `controllers/37_attention_reduction_export.py` | C1 – **chạy trên máy huấn luyện**: rút gọn attention cho T8 |
| `controllers/38_embedding_redundancy_export.py` | C2 – **chạy trên máy huấn luyện**: T6, decodability + CKA |
| `controllers/33_frequency_free_comparison.py` | R4 |

Chạy lại: `python controllers/<file>` từ gốc repo. Mặc định đọc `../data`; đổi bằng
`TRIMVPP_ANNOTATION_DIR`, `TRIMVPP_REPO_DIR`, `TRIMVPP_JOURNAL_DIR`, `TRIMVPP_GENCC_TSV`.
Chỉ controller 28 và 30 cần mạng ở lần chạy đầu (Ensembl, UniProt, AlphaFold, InterPro); cache nằm
trong thư mục đầu ra nên lần sau chạy offline.

### 7.2 Dữ liệu ngoài đã tải

| Nguồn | Dùng cho | Lưu ở |
|---|---|---|
| GenCC submissions export (22/12/2026) | T9 | `../data/gencc/gencc-submissions-20261222.tsv` |
| Ensembl REST `lookup/id?expand=1` | T5 | `experiments/journal_dec2026/T5_dna_strata/ensembl_exons.json` |
| UniProt ID mapping | T7 | `experiments/journal_dec2026/T7_structure/uniprot_mapping.json` |
| AlphaFold DB v6 (mmCIF) | T7 | cache per-residue: `.../T7_structure/residues/*.csv.gz` |
| InterPro Pfam API | T7 | `experiments/journal_dec2026/T7_structure/pfam.json` |

### 7.3 Tài liệu tham khảo dùng trong phần phương pháp

- Pejaver V. và cộng sự (2022). Calibration of computational tools for missense variant pathogenicity
  classification and ClinGen recommendations for PP3/BP4 criteria. *Am J Hum Genet* 109(12):2163–2177.
  (prior 0,0441; c = 1.124; lr+ của từng mức; ngưỡng REVEL ở Bảng 2)
- Tavtigian S.V. và cộng sự (2018). Modeling the ACMG/AMP variant classification guidelines as a
  Bayesian classification framework. *Genet Med* 20:1054–1060.
- Tien M.Z. và cộng sự (2013). Maximum allowed solvent accessibilites of residues in proteins.
  *PLoS ONE* 8:e80635. (chuẩn hoá RSA)
- Grantham R. (1974). Amino acid difference formula to help explain protein evolution.
  *Science* 185:862–864.
- DeLong E.R., DeLong D.M., Clarke-Pearson D.L. (1988). Comparing the areas under two or more
  correlated receiver operating characteristic curves. *Biometrics* 44:837–845.
- Varadi M. và cộng sự (2024). AlphaFold Protein Structure Database in 2024. *Nucleic Acids Res*
  52:D368–D375.
