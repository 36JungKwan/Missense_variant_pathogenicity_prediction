# Dự đoán và attention của TriMVPP

[Notebook 24](../controllers/24_shared_predictions_and_attention.ipynb) tạo các tệp trong thư mục này từ CSV nghiên cứu, checkpoint đã huấn luyện và token cache hiện có. Notebook chỉ chạy inference. Dùng `TRIMVPP_DATA_DIR`, `TRIMVPP_EXPERIMENTS_DIR` và `TRIMVPP_SHARED_DIR` để trỏ tới thư mục dữ liệu, thí nghiệm và đầu ra trên máy chạy.

## `predictions_all.parquet`

Mỗi dòng là dự đoán của một lần chạy cho một biến thể và một kịch bản. Có thể dùng `Dataset`, `Run_ID`, `Target_Config`, `Scenario` và `Variant_ID` làm khóa.

| Cột | Nội dung |
|---|---|
| `Dataset` | `Validation`, `Test` (Held-out), `ClinVarHQ`, `ProteinGym` hoặc `UniProt`. |
| `Variant_ID` | ID biến thể từ dữ liệu gốc. |
| `True_Label` | Nhãn tham chiếu, `0` benign và `1` pathogenic. |
| `Study`, `Condition` | Cặp định danh cấu hình. `full / Full` là mô hình đầy đủ. `feature_group_ablation / Drop_AF` loại cả hai cột AF. `feature_28_ablation / Drop_AF` chỉ loại cột `AF`. |
| `Run_ID`, `Seed`, `Target_Config` | Tên thư mục lần chạy, seed và cấu hình dữ liệu của checkpoint. |
| `Scenario` | `original` dùng AF quan sát, `af_zero` dùng raw AF bằng 0 sau chuẩn hóa, `af_median` dùng median từ Train3. |
| `Logit` | Đầu ra trước sigmoid. Trống với CSV ablation vì nguồn chỉ lưu xác suất và nhãn dự đoán. |
| `Probability_Pathogenic` | Xác suất lớp pathogenic. |
| `Predicted_Label` | Nhãn dự đoán nhị phân. Với Validation, tính từ xác suất và ngưỡng của lần chạy. Với các CSV nguồn, giữ nhãn đã lưu. |
| `Decision_Threshold` | Ngưỡng validation đã lưu cho lần chạy. |
| `Source_Path` | Đường dẫn tương đối với thư mục thí nghiệm. Trỏ đến CSV dự đoán gốc hoặc CSV chứa ngưỡng của lượt inference Validation. |
| `Checkpoint` | Đường dẫn tương đối với thư mục thí nghiệm tới checkpoint của lần chạy. |

| Nguồn | Phạm vi | Số dòng |
|---|---|---:|
| AF Intervention đã lưu | Full, 5 seed, 3 tập, 3 kịch bản | 124.050 |
| Ablation đã lưu | 44 cấu hình, 5 seed, 4 tập, `original` | 2.112.660 |
| Validation chạy inference | Full và LOGO Drop_AF, 5 seed, 13.701 biến thể, `original` | 137.010 |
| Tổng | | 2.373.720 |

Các dòng UniProt giữ cohort **1.333 biến thể** từ CSV ablation được yêu cầu. Bản UniProt đã sửa dùng trong Notebook 23 là một cohort khác.

## `attention_test_full.seed_*.parquet` và `attention_test_full.json`

Mỗi Parquet chứa 6.095 biến thể Held-out của một checkpoint Full. Năm tệp có tổng cộng 30.475 dòng. JSON ghi danh sách tệp, checkpoint, thứ tự các trục, hình dạng tensor và tên token. Mỗi vector trọng số là một danh sách `float16` trải phẳng theo thứ tự `[layer, head, query, key]` với trục key thay đổi nhanh nhất.

| Cột | Nội dung |
|---|---|
| `Variant_ID`, `True_Label`, `Seed` | ID, nhãn và seed để ghép với dự đoán `Test / full / original`. |
| `DNA_Valid`, `Protein_Valid` | Mỗi cột chứa 33 cờ theo offset từ −16 đến +16. Vị trí hợp lệ nếu REF hoặc ALT hợp lệ. Dùng cờ để lọc các vị trí padding khi phân tích query và key. |
| `AF_to_Protein` | Tensor `[3, 8, 2, 33]`. Query theo thứ tự `AF`, `gnomADe_AF`, key là mọi offset Protein. |
| `Protein_to_DNA` | Tensor `[3, 8, 33, 33]`. Query là mọi offset Protein, key là mọi offset DNA. |
| `Protein_to_Tabular` | Tensor `[3, 8, 33, 28]`. Query là mọi offset Protein, key là 20 feature bio/SpliceAI và 8 feature geometry theo thứ tự trong JSON. |

Các trọng số giữ nguyên cách chuẩn hóa trên context ghép của từng nhánh trong Stage E. Ví dụ, một hàng `AF_to_Protein` chỉ chứa phần key Protein trong context DNA + Protein, nên tổng trên 33 key Protein có thể nhỏ hơn 1.

Fusion của TriMVPP chỉ cho mỗi modality truy vấn hai modality còn lại. Vì vậy `Protein → Protein` không có trọng số trực tiếp trong Stage E. Hai cột `Protein_to_DNA` và `Protein_to_Tabular` chứa các hướng trực tiếp của query Protein.
