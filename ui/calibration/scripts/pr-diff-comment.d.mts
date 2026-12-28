export function escapeMdCell(value: unknown): string;

export function generatePrDiffMarkdown(
  baseReadings: unknown | null | undefined,
  headReadings: unknown,
  opts?: { prNumber?: string; sha?: string; previewUrl?: string; baseRef?: string },
): string;
