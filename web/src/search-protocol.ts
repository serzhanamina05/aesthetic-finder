type Job = { requestId: number; embeddingsUrl: string; dimension: number; count: number };

export type SearchRequest =
  | (Job & { kind: "search"; query: string; colors: string[]; palettes?: string[][] })
  | (Job & { kind: "related"; row: number });

export type SearchReply =
  | { requestId: number; type: "phase"; phase: "loading" | "encoding" }
  | { requestId: number; type: "progress"; percent: number }
  | { requestId: number; type: "results"; rows: number[] }
  | { requestId: number; type: "error"; message: string };
