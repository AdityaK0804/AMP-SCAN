import * as client from "./ampscanClient";

// The client leaves committed report JSON open-ended. Type the sections used by the charts.
type Score = Record<string, number>;
export type MetricsResponse = {
  api_version: string;
  v31_benchmark?: {
    throughput_cpu_4core?: Score;
    cohort_2b_clean_ood?: { n: number; metrics: Record<string, Score> };
  } | null;
  v30_intact_benchmark?: {
    v3_test_length_stratified?: Record<string, {
      v3_lgbm_485d?: Score;
      v3_stacked_ensemble?: Score;
    }>;
  } | null;
  v3_split_audit?: {
    verified_zero_leakage_all_pairs?: Score;
    splits?: { test?: Score };
  } | null;
};

type ReportHealth = Omit<client.HealthResponse, "status"> & {
  status: client.HealthResponse["status"] | "reports_only" | "reports_incomplete";
};

export const health = (): Promise<ReportHealth> => client.health();
export const metrics = (): Promise<MetricsResponse> => client.metrics();
