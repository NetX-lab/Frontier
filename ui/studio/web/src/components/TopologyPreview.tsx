import React from "react";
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
  const attnTp = asInt(params.replica_config_attn_tensor_parallel_size, 1);
  const attnDp = asInt(params.replica_config_attn_dp, 1);
  const moeTp = asInt(params.replica_config_moe_tensor_parallel_size, 1);
  const moeEp = asInt(params.replica_config_moe_expert_parallel_size, 1);
  const pp = asInt(params.replica_config_num_pipeline_stages, 1);
  const device = String(params.replica_config_device || "a100").toUpperCase();
  const basePerRep = pp * Math.max(attnTp * attnDp, moeTp * moeEp, 1);

  if (sysArch === "pd-disaggregation") {
    const pRep = asInt(params.cluster_config_prefill_cluster_num_replicas, 1);
    const dRep = asInt(params.cluster_config_decode_cluster_num_replicas, 1);
    const pDev = String(
      params.cluster_config_prefill_replica_config_device || params.replica_config_device || "a100",
    ).toUpperCase();
    const dDev = String(
      params.cluster_config_decode_replica_config_device || params.replica_config_device || "a100",
    ).toUpperCase();
    const pAttnTp = asInt(params.cluster_config_prefill_replica_config_attn_tensor_parallel_size, attnTp);
    const pAttnDp = asInt(params.cluster_config_prefill_replica_config_attn_dp, attnDp);
    const pMoeTp = asInt(params.cluster_config_prefill_replica_config_moe_tensor_parallel_size, moeTp);
    const pMoeEp = asInt(params.cluster_config_prefill_replica_config_moe_expert_parallel_size, moeEp);
    const pPp = asInt(params.cluster_config_prefill_replica_config_num_pipeline_stages, pp);
    const dAttnTp = asInt(params.cluster_config_decode_replica_config_attn_tensor_parallel_size, attnTp);
    const dAttnDp = asInt(params.cluster_config_decode_replica_config_attn_dp, attnDp);
    const dMoeTp = asInt(params.cluster_config_decode_replica_config_moe_tensor_parallel_size, moeTp);
    const dMoeEp = asInt(params.cluster_config_decode_replica_config_moe_expert_parallel_size, moeEp);
    const dPp = asInt(params.cluster_config_decode_replica_config_num_pipeline_stages, pp);
    const pGpus = pPp * Math.max(pAttnTp * pAttnDp, pMoeTp * pMoeEp, 1);
    const dGpus = dPp * Math.max(dAttnTp * dAttnDp, dMoeTp * dMoeEp, 1);
    const roles: RoleNode[] = [
      {
        role: "PREFILL",
        replicas: pRep,
        gpusPerReplica: Math.max(pGpus, 1),
        totalGpus: pRep * Math.max(pGpus, 1),
        detail: `${pRep} rep · TP${pAttnTp} EP${pMoeEp} · ${pDev}`,
        tone: "info",
      },
      {
        role: "DECODE",
        replicas: dRep,
        gpusPerReplica: Math.max(dGpus, 1),
        totalGpus: dRep * Math.max(dGpus, 1),
        detail: `${dRep} rep · TP${dAttnTp} EP${dMoeEp} · ${dDev}`,
        tone: "success",
      },
    ];
    return {
      sysArch,
      roles,
      totalGpus: roles.reduce((acc, r) => acc + r.totalGpus, 0),
      linkLabel: "KV Transfer",
    };
  }

  if (sysArch === "pd-af-disaggregation") {
    const pRep = asInt(params.cluster_config_prefill_cluster_num_replicas, 1);
    const daRep = asInt(params.cluster_config_decode_attn_cluster_num_replicas, 1);
    const dfRep = asInt(params.cluster_config_decode_ffn_cluster_num_replicas, 1);
    const pDev = String(
      params.cluster_config_prefill_replica_config_device || params.replica_config_device || "a100",
    ).toUpperCase();
    const daDev = String(
      params.cluster_config_decode_attn_replica_config_device || params.replica_config_device || "a100",
    ).toUpperCase();
    const dfDev = String(
      params.cluster_config_decode_ffn_replica_config_device || params.replica_config_device || "a100",
    ).toUpperCase();
    const pAttnTp = asInt(params.cluster_config_prefill_replica_config_attn_tensor_parallel_size, attnTp);
    const pAttnDp = asInt(params.cluster_config_prefill_replica_config_attn_dp, attnDp);
    const pMoeTp = asInt(params.cluster_config_prefill_replica_config_moe_tensor_parallel_size, moeTp);
    const pMoeEp = asInt(params.cluster_config_prefill_replica_config_moe_expert_parallel_size, moeEp);
    const pPp = asInt(params.cluster_config_prefill_replica_config_num_pipeline_stages, pp);
    const pPerRep = pPp * Math.max(pAttnTp * pAttnDp, pMoeTp * pMoeEp, 1);

    const daAttnTp = asInt(params.cluster_config_decode_attn_replica_config_attn_tensor_parallel_size, attnTp);
    const daAttnDp = asInt(params.cluster_config_decode_attn_replica_config_attn_dp, attnDp);
    const daPp = asInt(params.cluster_config_decode_attn_replica_config_num_pipeline_stages, pp);
    const daPerRep = daPp * daAttnTp * daAttnDp;

    const dfMoeTp = asInt(params.cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size, moeTp);
    const dfMoeEp = asInt(params.cluster_config_decode_ffn_replica_config_moe_expert_parallel_size, moeEp);
    const dfPp = asInt(params.cluster_config_decode_ffn_replica_config_num_pipeline_stages, pp);
    const dfPerRep = dfPp * Math.max(dfMoeTp * dfMoeEp, 1);
    const roles: RoleNode[] = [
      {
        role: "PREFILL",
        replicas: pRep,
        gpusPerReplica: pPerRep,
        totalGpus: pRep * pPerRep,
        detail: `${pRep} rep · TP${pAttnTp} EP${pMoeEp} · ${pDev}`,
        tone: "info",
      },
      {
        role: "DECODE_ATTN",
        replicas: daRep,
        gpusPerReplica: daPerRep,
        totalGpus: daRep * daPerRep,
        detail: `${daRep} rep · TP${daAttnTp}${daAttnDp > 1 ? ` DP${daAttnDp}` : ""} · ${daDev}`,
        tone: "success",
      },
      {
        role: "DECODE_FFN",
        replicas: dfRep,
        gpusPerReplica: dfPerRep,
        totalGpus: dfRep * dfPerRep,
        detail: `${dfRep} rep · EP${dfMoeEp} · ${dfDev}`,
        tone: "warning",
      },
    ];
    return {
      sysArch,
      roles,
      totalGpus: roles.reduce((acc, r) => acc + r.totalGpus, 0),
      linkLabel: "KV / M2N",
    };
  }

  const monoRep = asInt(params.cluster_config_num_replicas, 1);
  const roles: RoleNode[] = [
    {
      role: "MONOLITHIC",
      replicas: monoRep,
      gpusPerReplica: basePerRep,
      totalGpus: monoRep * basePerRep,
      detail: `${monoRep} rep · TP${attnTp} PP${pp} EP${moeEp} · ${device}`,
      tone: "info",
    },
  ];
  return {
    sysArch,
    roles,
    totalGpus: roles[0].totalGpus,
    linkLabel: null,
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
                <span>{topo.linkLabel}</span>
                <ArrowRight size={15} />
              </div>
            )}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
};
