import React from "react"
import { ArrowDown, ArrowUp, ArrowUpDown, BarChart3 } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { formatFeatureValue, missingNote } from "@/lib/features"
import { sotaLabelClass, sotaLabelTitle } from "@/lib/sota"
import type { BatchVariant, FeatureMeta } from "@/types"

export type SortState = { key: string; dir: "asc" | "desc" } | null

interface ResultsTableProps {
  rows: BatchVariant[]
  featureColumns: FeatureMeta[]
  sort: SortState
  newestId: number | null
  onSort: (key: string) => void
  onOpenDetail: (variantId: string) => void
  onOpenXai: (variantId: string) => void
}

// Ô cố định khi cuộn ngang (ID + Variant bên trái, nút XAI bên phải) cần nền riêng để che nội dung phía sau.
const stickyLeftId = "sticky left-0 z-10 w-16 min-w-16"
const stickyLeftVariant = "sticky left-16 z-10 min-w-48 border-r border-slate-200"
const stickyRight = "sticky right-0 z-10 border-l border-slate-200"
const thBase = "px-3 py-2.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500 whitespace-nowrap bg-slate-50"

/**
 * Bảng kết quả Batch: 7 cột kết quả + 28 đặc trưng + nút XAI, cuộn ngang.
 * Memo hoá: chỉ vẽ lại khi dữ liệu hoặc cách sắp xếp đổi (không theo đồng hồ "elapsed" của trang).
 */
export const ResultsTable = React.memo(function ResultsTable({
  rows, featureColumns, sort, newestId, onSort, onOpenDetail, onOpenXai,
}: ResultsTableProps) {
  const sortHeader = (key: string, label: React.ReactNode, title?: string, align: "left" | "right" = "right") => {
    const active = sort?.key === key
    const Icon = !active ? ArrowUpDown : sort.dir === "asc" ? ArrowUp : ArrowDown
    return (
      <button
        type="button"
        onClick={() => onSort(key)}
        title={title ? `${title}\n\nClick to sort` : "Click to sort"}
        className={`inline-flex items-center gap-1 hover:text-indigo-700 ${align === "right" ? "flex-row-reverse" : ""} ${
          active ? "text-indigo-700" : ""
        }`}
      >
        <Icon className={`h-3 w-3 shrink-0 ${active ? "opacity-100" : "opacity-40"}`} />
        <span>{label}</span>
      </button>
    )
  }

  return (
    <div className="max-h-[640px] overflow-auto">
      <table className="w-max min-w-full text-xs border-separate border-spacing-0">
        <thead className="sticky top-0 z-20">
          <tr>
            <th className={`${thBase} ${stickyLeftId} z-30 text-left border-b border-slate-200`}>{sortHeader("id", "ID", undefined, "left")}</th>
            <th className={`${thBase} ${stickyLeftVariant} z-30 text-left border-b`}>Variant</th>
            <th className={`${thBase} text-left border-b border-slate-200`}>Gene</th>
            <th className={`${thBase} text-left border-b border-slate-200`}>Consequence</th>
            <th className={`${thBase} text-right border-b border-slate-200`}>{sortHeader("probability", "Probability", "TriMVPP pathogenicity probability")}</th>
            <th className={`${thBase} text-left border-b border-slate-200`}>Classification</th>
            <th className={`${thBase} text-left border-b border-slate-200`}>ClinVar</th>
            <th
              className={`${thBase} text-left border-b border-slate-200 border-r`}
              title="AlphaMissense class as defined by its authors (Cheng et al., 2023)"
            >
              AlphaMissense
            </th>
            {featureColumns.map((f, i) => {
              const firstOfGroup = i === 0 || featureColumns[i - 1].group !== f.group
              return (
                <th
                  key={f.key}
                  className={`${thBase} text-right border-b border-slate-200 normal-case tracking-normal ${firstOfGroup ? "border-l" : ""}`}
                >
                  <div className="text-[9px] font-semibold uppercase tracking-wider text-indigo-500 text-right">
                    {firstOfGroup ? f.group : " "}
                  </div>
                  {sortHeader(f.key, f.short, `${f.name} (${f.key})\n${f.description}`)}
                </th>
              )
            })}
            <th className={`${thBase} ${stickyRight} z-30 text-center border-b`}>XAI</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((v) => {
            const rowBg = v.id === newestId ? "bg-indigo-50" : "bg-white"
            return (
              <tr
                key={`${v.variant_id}-${v.id}`}
                role="button"
                tabIndex={0}
                title="Open full variant detail"
                onClick={() => onOpenDetail(v.variant_id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault()
                    onOpenDetail(v.variant_id)
                  }
                }}
                className="group cursor-pointer focus:outline-none [&>td]:border-b [&>td]:border-slate-100 [&>td]:px-3 [&>td]:py-2.5 [&>td]:whitespace-nowrap hover:[&>td]:bg-indigo-50/70 focus-visible:[&>td]:bg-indigo-50"
              >
                <td className={`${stickyLeftId} ${rowBg} font-mono text-slate-500`}>#{v.id}</td>
                <td className={`${stickyLeftVariant} ${rowBg} font-medium text-indigo-700 group-hover:underline`}>{v.variant_id}</td>
                <td className={rowBg}>{v.gene}</td>
                <td className={`${rowBg} text-slate-600`}>{v.consequence}</td>
                <td className={`${rowBg} text-right`}>
                  <Badge variant={v.classification === "Pathogenic" ? "destructive" : "success"} className="font-mono text-xs">
                    {(v.trimvpp_probability * 100).toFixed(1)}%
                  </Badge>
                </td>
                <td className={`${rowBg} font-medium ${v.classification === "Pathogenic" ? "text-rose-700" : "text-emerald-700"}`}>
                  {v.classification}
                </td>
                <td className={`${rowBg} text-slate-600`}>{v.clinvar_ground_truth}</td>
                <td className={`${rowBg} border-r border-slate-200`}>
                  <Badge
                    variant="outline"
                    className={`text-[11px] cursor-help ${sotaLabelClass(v.sota_alphamissense_label)}`}
                    title={sotaLabelTitle("alphamissense", v.sota_alphamissense_label)}
                  >
                    {v.sota_alphamissense_label ?? "N/A"}
                  </Badge>
                </td>
                {featureColumns.map((f, i) => {
                  const shown = formatFeatureValue(v.features?.[f.key], f.kind)
                  const firstOfGroup = i === 0 || featureColumns[i - 1].group !== f.group
                  return (
                    <td
                      key={f.key}
                      className={`${rowBg} text-right font-mono ${shown === null ? "text-slate-300" : "text-slate-700"} ${
                        firstOfGroup ? "border-l border-slate-200" : ""
                      }`}
                      title={shown === null ? missingNote(f.kind) : undefined}
                    >
                      {shown ?? "—"}
                    </td>
                  )
                })}
                <td className={`${stickyRight} ${rowBg} text-center`}>
                  <Button
                    variant="outline"
                    size="sm"
                    className="h-7 px-2 text-xs text-indigo-600 border-indigo-200 hover:bg-indigo-50"
                    title="Open IG & attention for this variant"
                    onClick={(e) => {
                      e.stopPropagation()
                      onOpenXai(v.variant_id)
                    }}
                  >
                    <BarChart3 className="h-3 w-3 mr-1" />
                    XAI
                  </Button>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
})
