import React from "react";
import { activeRoles, replicasKey, roleValue } from "../topology";
import { ArrowRight, Cpu } from "lucide-react";
import { StatusBadge } from "@frontier/ui-shared";

export interface RoleNode {
  role: string;
  replicas: number;
  gpusPerReplica: number;
  totalGpus: number;
  detail: string;
  tone: "info" | "success" | "warning";
}

function asInt(val: unknown, fallback: number): number {
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : fallback;
}

export function computeTopologySummary(params: Record<string, unknown>): {
  sysArch: string;
  roles: RoleNode[];
  totalGpus: number;
  linkLabel: string | null;
} {
  const sysArch = String(params.sys_arch || "co-location");
  const dp = asInt(params.replica_config_attn_dp, 1);
  const roles = activeRoles(sysArch).map((role, index): RoleNode => {
    const replicas = asInt(params[replicasKey(role)], 1);
    const read = (field: string) => roleValue(params, role, field);
    const device = String(read("device") || "a100").toUpperCase();
    const pp = asInt(read("num_pipeline_stages"), 1);
    const ep = asInt(read("moe_expert_parallel_size"), 1);
    const ffn = role === "decode_ffn";
    const tp = asInt(read(ffn ? "moe_tensor_parallel_size" : "attn_tensor_parallel_size"), 1);
    const gpusPerReplica = pp * tp * (ffn ? ep : dp);
    const parallelism = [`TP${tp}`, `PP${pp}`];
    if (!ffn && dp > 1) parallelism.push(`DP${dp}`);
    if (role !== "decode_attn" && ep > 1) parallelism.push(`EP${ep}`);
    return {
      role: role.toUpperCase(),
      replicas,
      gpusPerReplica,
      totalGpus: replicas * gpusPerReplica,
      detail: `${replicas} rep · ${parallelism.join(" ")} · ${device}`,
      tone: index === 0 ? "info" : index === 1 ? "success" : "warning",
    };
  });
  return {
    sysArch,
    roles,
    totalGpus: roles.reduce((sum, node) => sum + node.totalGpus, 0),
    linkLabel: roles.length > 1 ? "KV Transfer" : null,
  };
}

export const TopologyPreview: React.FC<{ params: Record<string, unknown> }> = ({ params }) => {
  const topo = computeTopologySummary(params);
  const cudaGraph =
    topo.sysArch === "pd-af-disaggregation"
      ? params.use_cuda_graph
        ? "af"
        : "none"
      : String(params.decode_cuda_graph_mode || "none");

  return (
    <div className="fr-card" style={{ padding: "12px 14px" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 10,
        }}
      >
        <h3
          style={{
            margin: 0,
            fontSize: 13.5,
            fontWeight: 700,
            display: "inline-flex",
            alignItems: "center",
            gap: 6,
          }}
        >
          <Cpu size={15} /> Live Serving Topology Preview
        </h3>
        <StatusBadge label={`${topo.totalGpus} GPU(s)`} tone="info" />
      </div>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 6,
          flexWrap: "nowrap",
          overflowX: "auto",
        }}
      >
        {topo.roles.map((node, idx) => (
          <React.Fragment key={node.role}>
            <div
              style={{
                flex: "1 1 0",
                minWidth: 92,
                padding: "9px 8px",
                borderRadius: 8,
                border: "1px solid var(--fr-border-strong)",
                backgroundColor:
                  node.tone === "info"
                    ? "var(--fr-info-bg)"
                    : node.tone === "success"
                      ? "var(--fr-success-bg)"
                      : "var(--fr-warning-bg)",
                textAlign: "center",
              }}
            >
              <div className="fr-mono" style={{ fontSize: 12, fontWeight: 700 }}>
                {node.role}
              </div>
              <div style={{ fontSize: 11.5, color: "var(--fr-text-secondary)", marginTop: 3 }}>
                {node.detail}
              </div>
              <div className="fr-mono" style={{ fontSize: 11, color: "var(--fr-text-muted)", marginTop: 2 }}>
                {node.totalGpus} GPU · CG={cudaGraph}
              </div>
            </div>
            {idx < topo.roles.length - 1 && (
              <div
                style={{
                  display: "flex",
                  flexDirection: "column",
                  alignItems: "center",
                  fontSize: 10.5,
                  color: "var(--fr-warning)",
                  fontWeight: 600,
                }}
              >
                <span>{idx === 0 ? topo.linkLabel : "M2N"}</span>
                <ArrowRight size={15} />
              </div>
            )}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
};
