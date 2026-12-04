// 28 đặc trưng dạng bảng: tải danh mục (tên, nhóm, ý nghĩa) và định dạng giá trị gốc để hiển thị / xuất CSV.
import { useEffect, useState } from "react"
import { fetchFeatureCatalog } from "@/services/api"
import type { FeatureMeta } from "@/types"

/** Danh mục 28 đặc trưng theo thứ tự của mô hình; mảng rỗng khi backend chưa trả lời. */
export function useFeatureCatalog(): FeatureMeta[] {
  const [catalog, setCatalog] = useState<FeatureMeta[]>([])
  useEffect(() => {
    let mounted = true
    fetchFeatureCatalog().then((items) => mounted && setCatalog(items))
    return () => {
      mounted = false
    }
  }, [])
  return catalog
}

/** Giá trị hiển thị theo kiểu đặc trưng; null = thiếu dữ liệu. */
export function formatFeatureValue(value: number | null | undefined, kind: FeatureMeta["kind"]): string | null {
  if (value === null || value === undefined || !Number.isFinite(value)) return null
  switch (kind) {
    case "af":
      return value === 0 ? "0" : value < 0.001 ? value.toExponential(2) : value.toFixed(4)
    case "position":
      return String(Math.round(value))
    case "geometry":
      return Math.abs(value) >= 1000 ? value.toFixed(0) : value.toPrecision(4)
    default:
      return value.toFixed(3)
  }
}

/** Lý do thiếu giá trị: AF thiếu nghĩa là không gặp trong quần thể (mô hình dùng 0), còn lại được điền giá trị huấn luyện. */
export function missingNote(kind: FeatureMeta["kind"]): string {
  return kind === "af" ? "not observed (AF = 0)" : "n/a (imputed)"
}

/** Nhóm liên tiếp theo `group` để vẽ dòng tiêu đề nhóm (giữ đúng thứ tự danh mục). */
export function groupCatalog(catalog: FeatureMeta[]): { group: string; items: FeatureMeta[] }[] {
  const groups: { group: string; items: FeatureMeta[] }[] = []
  for (const item of catalog) {
    const last = groups[groups.length - 1]
    if (last && last.group === item.group) last.items.push(item)
    else groups.push({ group: item.group, items: [item] })
  }
  return groups
}
