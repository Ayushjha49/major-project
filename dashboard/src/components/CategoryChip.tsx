import type { Category } from "../api/types";

/** A category badge: always text as well as colour (never colour alone). `lg` on alert cards and the
 *  queue, `sm` in secondary lists. */
export function CategoryChip({ category, label, size = "md" }: {
  category: Category | "" | null;
  label?: string;
  size?: "sm" | "md" | "lg";
}) {
  if (!category) return <span className={`chip chip-${size} chip-none`}>{label ?? "—"}</span>;
  return (
    <span className={`chip chip-${size} chip-${category.toLowerCase()}`} data-category={category}>
      {label ?? category}
    </span>
  );
}
