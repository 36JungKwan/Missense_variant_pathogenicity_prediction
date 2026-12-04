from typing import Any, Dict, List

from fastapi import APIRouter

from app.core.feature_catalog import FEATURE_CATALOG

router = APIRouter()


@router.get("/meta")
def get_feature_catalog() -> List[Dict[str, Any]]:
    """28 đặc trưng dạng bảng theo thứ tự cố định: key, tên, tên ngắn (tiêu đề cột), nhóm, kiểu định dạng, ý nghĩa."""
    return FEATURE_CATALOG
