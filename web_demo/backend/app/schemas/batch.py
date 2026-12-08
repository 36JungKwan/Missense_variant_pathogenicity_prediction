from typing import Optional, Literal, Dict
from pydantic import BaseModel
from app.core.constants import ClassificationLabel, PredictionLabel
from app.core.sota_labels import SotaLabel


class BatchVariant(BaseModel):
    id: int
    variant_id: str
    gene: str
    consequence: str
    trimvpp_probability: float
    classification: PredictionLabel
    clinvar_ground_truth: ClassificationLabel
    # Chỉ nhãn AlphaMissense (phân loại của tác giả), không gửi điểm số
    sota_alphamissense_label: Optional[SotaLabel] = None
    danger_rank: int
    # 28 đặc trưng dạng bảng, giá trị gốc (None = thiếu dữ liệu)
    features: Dict[str, Optional[float]] = {}


class BatchStreamEvent(BaseModel):
    type: Literal["variant_stream", "variant_skipped", "stream_status", "stream_completed", "stream_error"]
    progress_percent: int
    variant: Optional[BatchVariant] = None
    variant_id: Optional[str] = None
    detected_consequence: Optional[str] = None
    reason: Optional[str] = None
    error_code: Optional[str] = None
    summary: Optional[Dict[str, int]] = None
    # stream_status: tiến độ theo khối (annotating = VEP + SpliceAI, classifying = FM + dự đoán)
    stage: Optional[Literal["annotating", "classifying"]] = None
    status: Optional[str] = None
    chunk: Optional[int] = None
    total_chunks: Optional[int] = None
    total_variants: Optional[int] = None
    chunk_size: Optional[int] = None  # số biến thể mỗi khối (khối cuối có thể ít hơn), để frontend ước tính thời gian còn lại