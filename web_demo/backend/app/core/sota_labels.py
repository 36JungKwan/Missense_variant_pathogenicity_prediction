"""Nhãn của các công cụ so sánh (chỉ hiển thị nhãn, không hiển thị điểm), theo phân loại đã công bố:

- AlphaMissense: 3 lớp do tác giả công bố (Cheng et al., Science 2023):
  likely benign < 0.34, ambiguous 0.34-0.564, likely pathogenic > 0.564.
- REVEL: ngưỡng hiệu chỉnh của ClinGen cho tiêu chí ACMG/AMP PP3/BP4 (Pejaver et al., AJHG 2022):
  likely pathogenic >= 0.644 (PP3), likely benign <= 0.290 (BP4), ở giữa là indeterminate (đúng thuật ngữ của ClinGen).
"""
from __future__ import annotations

from typing import Literal, Optional

SotaLabel = Literal["Likely pathogenic", "Ambiguous", "Indeterminate", "Likely benign"]


def alphamissense_label(score: Optional[float]) -> Optional[SotaLabel]:
    if score is None:
        return None
    if score > 0.564:
        return "Likely pathogenic"
    if score < 0.34:
        return "Likely benign"
    return "Ambiguous"


def revel_label(score: Optional[float]) -> Optional[SotaLabel]:
    if score is None:
        return None
    if score >= 0.644:
        return "Likely pathogenic"
    if score <= 0.290:
        return "Likely benign"
    return "Indeterminate"
