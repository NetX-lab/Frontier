# The vLLM version is a simulator input, and measured data lives under one directory per version

Frontier models serving-engine control logic (DP placement, the DP forward start, CUDA Graph capture, KV transfer completion) and prices operators from data measured under one vLLM build. Both differ between vLLM releases and forks: the same model and topology run differently under v0.10.2, v0.28.0 and the Step-5 build, and operator tables measured under one build do not price another. We make the vLLM version an explicit input, `--vllm_version`, backed by a version table that names the behavior variant of each version-dependent component and the default and allowed values of each version-dependent setting, and we place measured data under `data/profiling/vllm/<version>/`. The alternatives were to infer the behavior from the model (the GLM branch enabled the DP rendezvous for `profile_id == "deepseek_v4"`), to expose one flag per behavior, or to keep one branch per version. Inferring from the model attaches engine behavior to the wrong owner and breaks when a second model runs on the same engine. One flag per behavior lets users combine behaviors that no engine has. One branch per version duplicates every shared fix.

## Consequences

- Components read their behavior variant by name and never compare the version label. A new fork needs one table entry, plus an implementation only for a behavior no existing variant covers.
- A value the user gives is never rewritten. An unset version-dependent setting takes the version default only where its component is active, and a given value outside the version's allowed values stops the run.
- `v0.10.2` is the default and keeps `main`'s behavior. A change to a `v0.10.2` result needs an approved fidelity fix.
- The default input paths resolve only into the selected version's directory, so a run never reads another version's data by default. Explicit per-file paths stay available; the run's `config.json` records each path as given, next to `vllm_version`.
- With dummy timing off, startup lists every missing compute table of the selected version with the command that produces it, instead of reading another version's table.
- Profilers take the same `--vllm_version` and write their default output into the selected version's directory.
- The version table records the `vllm.__version__` that each label corresponds to. Image digests and source revisions are not part of the table. A profiler that starts vLLM compares the installed version with this entry before it measures.
- `vllm_version` is not part of the predictor cache key. The key already hashes the content of each input table, and the tables differ per version.
