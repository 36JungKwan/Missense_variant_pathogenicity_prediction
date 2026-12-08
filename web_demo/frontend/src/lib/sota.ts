// Nhãn của AlphaMissense / REVEL (không hiển thị điểm số): màu hiển thị, chú thích khi di chuột và mức đồng thuận với TriMVPP.
import type { SotaLabel } from "@/types"

export type SotaTool = "alphamissense" | "revel"

/** Lớp Tailwind cho badge nhãn: đỏ = likely pathogenic, xanh = likely benign, vàng = vùng không kết luận. */
export function sotaLabelClass(label: SotaLabel | null | undefined): string {
  if (label === "Likely pathogenic") return "bg-rose-50 text-rose-700 border-rose-200"
  if (label === "Likely benign") return "bg-emerald-50 text-emerald-700 border-emerald-200"
  if (label) return "bg-amber-50 text-amber-700 border-amber-200"
  return "bg-slate-50 text-slate-500 border-slate-200"
}

const SOURCE: Record<SotaTool, string> = {
  alphamissense: "AlphaMissense class as defined by its authors (Cheng et al., 2023).",
  revel: "REVEL class from the ClinGen calibration for the ACMG/AMP PP3 and BP4 criteria (Pejaver et al., 2022).",
}

const MEANING: Record<SotaTool, Record<SotaLabel, string>> = {
  alphamissense: {
    "Likely pathogenic": "AlphaMissense predicts the variant as likely pathogenic.",
    "Likely benign": "AlphaMissense predicts the variant as likely benign.",
    Ambiguous:
      "AlphaMissense is not confident enough to call the variant pathogenic or benign. Its authors define this middle " +
      "class so that the two outer classes reach about 90% precision on ClinVar.",
    Indeterminate: "",
  },
  revel: {
    "Likely pathogenic": "The REVEL score is strong enough to be used as evidence of pathogenicity (PP3).",
    "Likely benign": "The REVEL score is strong enough to be used as evidence of a benign effect (BP4).",
    Indeterminate:
      "The REVEL score is not strong enough to be used as evidence of pathogenicity (PP3) or of a benign effect (BP4).",
    Ambiguous: "",
  },
}

/** Chú thích khi di chuột lên nhãn: ý nghĩa của nhãn và nguồn phân loại. */
export function sotaLabelTitle(tool: SotaTool, label: SotaLabel | null | undefined): string {
  if (!label) return "dbNSFP has no score for this variant."
  return `${MEANING[tool][label]}\n${SOURCE[tool]}`
}

export type Agreement = "Agrees" | "Disagrees" | "Inconclusive" | "N/A"

/** So nhãn của công cụ với nhãn TriMVPP; vùng ambiguous / indeterminate không được tính là đồng ý hay không. */
export function sotaAgreement(label: SotaLabel | null | undefined, trimvppLabel: string): Agreement {
  if (!label) return "N/A"
  if (label === "Likely pathogenic") return trimvppLabel === "Pathogenic" ? "Agrees" : "Disagrees"
  if (label === "Likely benign") return trimvppLabel === "Benign" ? "Agrees" : "Disagrees"
  return "Inconclusive"
}

/** Chú thích khi di chuột lên cột Agreement. */
export const AGREEMENT_TITLE: Record<Agreement, string> = {
  Agrees: "The tool predicts the same class as TriMVPP.",
  Disagrees: "The tool predicts the opposite class to TriMVPP.",
  Inconclusive:
    "The tool's prediction is ambiguous or indeterminate, so it is counted neither as agreement nor as disagreement " +
    "with TriMVPP.",
  "N/A": "dbNSFP has no score for this variant, so no comparison is possible.",
}
