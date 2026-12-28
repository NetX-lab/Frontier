type Params = Record<string, unknown>;

const pdd = "pd-disaggregation";
export const af = "pd-af-disaggregation";
const roles = ["prefill", "decode_attn", "decode_ffn", "decode"] as const;
type Role = typeof roles[number] | "monolithic";
export const activeRoles = (arch: unknown): Role[] =>
  arch === af ? ["prefill", "decode_attn", "decode_ffn"] :
  arch === pdd ? ["prefill", "decode"] : ["monolithic"];

export const replicasKey = (role: Role) =>
  role === "monolithic" ? "cluster_config_num_replicas" : `cluster_config_${role}_cluster_num_replicas`;
const prefix = (role: Role) => role === "monolithic" ? "" : `cluster_config_${role}_`;
export const replicaKey = (role: Role, field: string) => `${prefix(role)}replica_config_${field}`;
export const roleValue = (params: Params, role: Role, field: string) =>
  params[replicaKey(role, field)] ?? params[replicaKey("monolithic", field)];

const expertFields = ["moe_expert_parallel_size", "total_expert_num", "router_topk"];
const layout = ["device", "num_pipeline_stages", "attn_tensor_parallel_size", "moe_tensor_parallel_size", ...expertFields];
const attnBatches = "cluster_config_decode_attn_af_pipeline_num_micro_batch";
const ffnBatches = "cluster_config_decode_ffn_af_pipeline_num_micro_batch";

export function fixedFields(arch: unknown, moe: boolean): Params {
  if (arch === pdd) return {
    enable_parallel_clusters: false,
    ...(!moe && { replica_config_attn_dp: 1 }),
  };
  if (arch !== af) return {};
  return {
    enable_parallel_clusters: false,
    replica_config_attn_dp: 1,
    cluster_scheduler_config_type: "round_robin",
    cluster_config_decode_attn_replica_config_num_pipeline_stages: 1,
    cluster_config_decode_ffn_replica_config_num_pipeline_stages: 1,
    vllm_v1_scheduler_config_enable_prefix_caching: false,
    decode_cuda_graph_mode: "none",
  };
}

export function visibleField(name: string, arch: unknown, moe: boolean) {
  const split = arch === pdd || arch === af;
  const role = roles.find((r) => name.startsWith(prefix(r)));
  if (role && !activeRoles(arch).includes(role)) return false;
  if (name === replicasKey("monolithic")) return !split;
  if (name === "enable_parallel_clusters" || name.includes("kv_cache_transfer_config_")) return split;
  if (name === "cluster_config_cluster_type" || name === "cluster_config_af_pipeline_num_micro_batch" ||
      name === "cluster_config_decode_attn_use_cuda_graph" ||
      name === "cluster_config_decode_attn_cudagraph_capture_sizes" ||
      name === "cluster_config_decode_attn_replica_scheduler_config_batch_size_cap" ||
      name === ffnBatches || name.startsWith("collective_sim_cc_backend_config_runtime_")) return false;
  if (name === "use_cuda_graph" || /m2_?n_transfer_config_/.test(name)) return arch === af;
  if (arch === af && (name === "decode_cuda_graph_mode" || name === "enable_thinking_mode" ||
    name.startsWith("thinking_") || name.startsWith("speculative_decoding_config_") ||
    name === "replica_config_moe_all2all_backend")) return false;

  const field = name.slice(prefix(role ?? "monolithic").length);
  if (field.startsWith("replica_config_")) {
    const suffix = field.slice("replica_config_".length);
    if (split && !role && layout.includes(suffix)) return false;
    if (suffix === "local_expert_num" || suffix === "cluster_prefix") return false;
    if (!moe && (expertFields.includes(suffix) || suffix.startsWith("moe_"))) {
      return role === "decode_ffn" && suffix === "moe_tensor_parallel_size";
    }
  }
  return true;
}

export function changeTopology(params: Params, name: string, value: unknown, moe: boolean, afDefaults?: Params): Params {
  const next: Params = { ...params, [name]: value };
  if (name === attnBatches) next[ffnBatches] = value;
  if (name === "replica_config_model_name") {
    // Re-resolve experts from the new model across monolithic + every role instead of
    // retaining stale preset routing or forcing attn_dp=1 on MoE PDD switches (P1-14).
    const allRoles: Role[] = ["monolithic", ...roles];
    for (const role of allRoles) {
      for (const field of expertFields) delete next[replicaKey(role, field)];
      if (role !== "decode_ffn") delete next[replicaKey(role, "moe_tensor_parallel_size")];
    }
  }
  if (name === "use_cuda_graph" || name === "decode_cuda_graph_mode") {
    const cgActive =
      next.use_cuda_graph === true ||
      (typeof next.decode_cuda_graph_mode === "string" &&
        next.decode_cuda_graph_mode.trim().toLowerCase() !== "" &&
        next.decode_cuda_graph_mode.trim().toLowerCase() !== "none");
    if (!cgActive) {
      delete next.cudagraph_capture_sizes;
    }
  }
  if (name !== "sys_arch") return next;

  // Carry common roles across architectures. Seed new roles from the source
  // monolith or the corresponding half of a split decode cluster.
  const previous = activeRoles(params.sys_arch);
  for (const role of activeRoles(value)) {
    if (previous.includes(role)) continue;
    const source = previous[0] === "monolithic" || role === "monolithic" ? previous[0] :
      previous.includes("decode") ? "decode" : "decode_attn";
    next[replicasKey(role)] = params[replicasKey(source)] ?? 1;
    for (const field of layout) {
      const attention = field === "attn_tensor_parallel_size";
      const ffn = field === "moe_tensor_parallel_size" || expertFields.includes(field);
      if ((role === "decode_attn" && ffn) || (role === "decode_ffn" && attention)) continue;
      const from = source === "decode_attn" && ffn ? "decode_ffn" : source;
      const inherited = roleValue(params, from, field);
      if (inherited != null) next[replicaKey(role, field)] = inherited;
    }
  }
  if (value === af) {
    next[attnBatches] = afDefaults?.[attnBatches] ?? 1;
    next.cluster_config_decode_attn_micro_batch_size = afDefaults?.cluster_config_decode_attn_micro_batch_size;
    next.cluster_config_decode_ffn_replica_scheduler_config_type =
      afDefaults?.cluster_config_decode_ffn_replica_scheduler_config_type;
  } else if (params.sys_arch === af) {
    next.replica_scheduler_config_type = params.cluster_config_prefill_replica_scheduler_config_type ??
      params.replica_scheduler_config_type;
  }
  for (const key of Object.keys(next)) {
    if (!visibleField(key, value, moe)) delete next[key];
  }
  if (value === af) next[ffnBatches] = next[attnBatches];
  if (value === af || params.sys_arch === af) delete next.cudagraph_capture_sizes;
  return Object.assign(next, fixedFields(value, moe));
}
