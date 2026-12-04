import type { Category } from "../api/types";

/** A category is always shown as text as well as colour (never colour alone). */
export function CategoryChip({ category, label }: { category: Category | "" | null; label?: string }) {
  if (!category) return <span className="chip chip-none">{label ?? "—"}</span>;
  return (
    <span className={`chip chip-${category.toLowerCase()}`} data-category={category}>
      {label ?? category}
    </span>
  );
}
