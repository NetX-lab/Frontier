export const algorithms: Record<string, string> = {
  random_forrest: "Random Forest",
  linear_regression: "Linear Regression",
};

export function predictorLabel(name?: string | null): string {
  if (name === "roofline") return "Roofline";
  if (name === "dummy") return "Dummy";
  return name && Object.hasOwn(algorithms, name) ? `Learned · ${algorithms[name]}` : "Unknown";
}

export function predictorOwner(field: string): string | undefined {
  const prefix = field.split("_execution_time_predictor_config_", 1)[0];
  return prefix === "roofline" || Object.hasOwn(algorithms, prefix) ? prefix : undefined;
}

export function selectPredictor(params: Record<string, unknown>, name: string, dummy: boolean) {
  const next = { ...params };
  for (const key of Object.keys(next)) {
    const owner = predictorOwner(key);
    if (owner && (owner !== name || (!dummy && key.endsWith("_dummy_execution_time_ms")))) {
      delete next[key];
    }
  }
  next.execution_time_predictor_config_type = name;
  if (name !== "roofline") next[`${name}_execution_time_predictor_config_enable_dummy_mode`] = dummy;
  return next;
}
