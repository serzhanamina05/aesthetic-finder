export function normalizeQuery(value: string): string {
  const cleaned = value.normalize("NFC").trim().replace(/\s+/gu, " ");
  return Array.from(cleaned).slice(0, 500).join("").trimEnd();
}
