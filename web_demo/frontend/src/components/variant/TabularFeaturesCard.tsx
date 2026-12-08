import React from "react"
import { TableProperties } from "lucide-react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { formatFeatureValue, groupCatalog, missingNote } from "@/lib/features"
import type { FeatureMeta, TabularValues } from "@/types"

interface TabularFeaturesCardProps {
  catalog: FeatureMeta[]
  values: TabularValues
  /** module Bio + Geom + SpliceAI có được mô hình đang chọn sử dụng hay không */
  usedByModel: boolean
}

/** 28 đặc trưng dạng bảng của biến thể (giá trị gốc), mỗi đặc trưng một hàng kèm ý nghĩa. */
export const TabularFeaturesCard: React.FC<TabularFeaturesCardProps> = ({ catalog, values, usedByModel }) => {
  if (catalog.length === 0) return null
  const missing = catalog.filter((f) => values[f.key] === null || values[f.key] === undefined).length
  return (
    <Card className="border-slate-200 shadow-sm">
      <CardHeader className="pb-3">
        <CardTitle className="text-base flex flex-wrap items-center justify-between gap-2">
          <span className="flex items-center gap-2">
            <TableProperties className="h-4 w-4 text-amber-600" />
            Tabular Features ({catalog.length})
          </span>
          <span className="flex items-center gap-2">
            {missing > 0 && (
              <Badge variant="outline" className="text-xs border-slate-200 text-slate-600">
                {missing} missing
              </Badge>
            )}
            {!usedByModel && (
              <Badge variant="outline" className="text-xs border-amber-300 bg-amber-50 text-amber-700">
                Not used by the current configuration
              </Badge>
            )}
          </span>
        </CardTitle>
        <CardDescription className="text-xs">
          Raw values extracted for this variant: allele frequencies and conservation scores from dbNSFP, SpliceAI scores,
          and the geometry of the variant in the DNA and protein foundation-model spaces. They are normalized before
          entering the Bio + Geom + SpliceAI module; missing values are filled as noted.
        </CardDescription>
      </CardHeader>
      <CardContent className="p-0 overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-y border-slate-200 bg-slate-50 text-left text-[11px] uppercase tracking-wider text-slate-500">
              <th className="px-6 py-2.5 font-semibold w-[28%]">Feature</th>
              <th className="px-4 py-2.5 font-semibold text-right w-[14%]">Value</th>
              <th className="px-6 py-2.5 font-semibold">Meaning</th>
            </tr>
          </thead>
          <tbody>
            {groupCatalog(catalog).map(({ group, items }) => (
              <React.Fragment key={group}>
                <tr className="bg-slate-50/60">
                  <td colSpan={3} className="px-6 pt-3 pb-1.5 text-[11px] font-bold uppercase tracking-wider text-indigo-700">
                    {group} <span className="font-medium text-slate-400 normal-case tracking-normal">({items.length})</span>
                  </td>
                </tr>
                {items.map((f) => {
                  const shown = formatFeatureValue(values[f.key], f.kind)
                  return (
                    <tr key={f.key} className="border-b border-slate-100 align-top hover:bg-slate-50/70">
                      <td className="px-6 py-2">
                        <div className="font-medium text-slate-800">{f.name}</div>
                        <div className="font-mono text-[10px] text-slate-400">{f.key}</div>
                      </td>
                      <td className="px-4 py-2 text-right font-mono whitespace-nowrap">
                        {shown !== null ? (
                          <span className="text-slate-900 font-semibold">{shown}</span>
                        ) : (
                          <span className="text-slate-400 italic">{missingNote(f.kind)}</span>
                        )}
                      </td>
                      <td className="px-6 py-2 text-slate-600 leading-relaxed">{f.description}</td>
                    </tr>
                  )
                })}
              </React.Fragment>
            ))}
          </tbody>
        </table>
      </CardContent>
    </Card>
  )
}
