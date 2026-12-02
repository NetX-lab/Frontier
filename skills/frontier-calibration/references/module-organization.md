# Module Organization

Read this file before creating, moving, renaming, or splitting a module under
`frontier/`. It owns where a module goes. `contract.md`, "Profiling Input
Categories", owns the category of a measured input, and `repair-approval.md`
owns the approval a change needs. The place of a core module is a decision for
the user: prepare the placement with the five questions below and ask before
the module or its public name exists.

The rules were written while reorganizing `frontier/profiling/`, and the
examples come from that package. They apply to every package under `frontier/`.

## Rules

- **O1. One axis per level.** The directories and files at one level of a
  package are peers on one stated axis. `frontier/profiling/` is divided by
  input category, and the `compute` category is written out at the top level
  as its three operator classes (`linear_op`, `attention`, `moe`). A model, an
  engine version, or a campaign is never a directory beside them. The same
  holds one level down: under an operator class every member directory is one
  operator family. A model is never a member. A model enters profiling as a
  config that selects families (`frontier/attention/model_binding.py`) and
  producers (`COMPUTE_PROFILERS` in
  `frontier/execution_time_predictor/required_compute_inputs.py`).
- **O2. First level of a package.** It holds the package's main entry point
  and the modules that two or more of its members use. Everything that belongs
  to one member is in that member's subpackage.
- **O3. When a subpackage is required.** Three or more files that belong to
  one member, among files that do not, become a subpackage, and the files drop
  the member prefix. One or two such files keep the prefix and stay. A package
  whose files are all peers on the package's axis stays flat, whatever their
  number. A member is a registered family, an operator subclass, a backend, a
  producer with its own measurement method, or a named table. A shared name
  prefix alone does not make a member: files that import their parent level
  while the parent level imports them, such as the mixins of one class or the
  modes of one benchmark, stay together.
- **O4. Names.** A member subpackage is named after the operator family or the
  established table name (`dsa`, `gdn`, `kernel_gap`). The name tells a model's
  operator from the model: where the registered family id carries a model
  name, the directory is the model's short name, in the spelling the tree
  already uses, with the operator suffix `_attn`. The family
  `deepseek_v4_attention` gets `dsv4_attn` and `step5_attention` gets
  `step5_attn`; the model name alone is never the directory. A file keeps its
  name when it moves, apart from the dropped member prefix; any other rename
  needs its own reason. No file repeats the name of its package.
- **O5. Shared packages.** A shared package holds only helpers that two or
  more member packages use, and it imports no member package. A helper with
  one user lives with that user. A package has one shared package, not a
  `common` and a `utils` side by side.
- **O6. Import direction.**
  (a) The member packages, with each subpackage counted as a package, have a
  stated order and import only downward. The package import graph has no
  cycle. Imports inside functions count.
  For the two owner/backend plugin pairs `frontier/profiling/attention/standalone`
  with `frontier/profiling/attention/standalone/backends` and
  `frontier/profiling/cpu_overhead` with `frontier/profiling/cpu_overhead/backends`,
  each owner package and its internal `backends` subpackage are counted as one
  boundary in the package import graph; their internal edges remain visible, and
  all cross-boundary edges (including imports inside functions) must stay
  cycle-free. No other `backends` directory is exempted.
  (b) A `schema.py` that imports nothing from Frontier is a leaf and may be
  imported from any package, including the runtime.
  (c) The runtime imports from `frontier/profiling` only schema, validation,
  and contract modules that load without `torch` and `vllm` and hold no
  command line and no runner. The list is the `RUNTIME_IMPORTS` table of
  `tests/unit/test_profiling_runtime_boundary.py`.
  (d) `frontier/profiling` does not import `frontier/execution_time_predictor`
  or `frontier/scheduler`.
- **O7. Category, code, and data agree.** Every measured input has one
  category (`contract.md`, "Profiling Input Categories"). The package that
  produces an input, the data directory that holds it, and its category row
  name the same category.
- **O8. Campaign code is not package code.** Job launchers, staging scripts,
  campaign plans, and one-off probes live under `tests/`. A module that only
  stages or calls producers for one model is campaign code.
- **O9. Placement is final.** A file is placed where these rules put it, not
  where it is convenient for the current change. A remaining exception is
  written into the table below with its reason and the change that removes it.
- **O10. Package files.** A package `__init__.py` is empty or holds a
  docstring: no definition and no import. Code lives in named modules, and a
  user imports a name from the module that defines it.

## Five Questions for a Placement

Answer each in the proposal, with the code that was read as evidence.

1. Which axis does this level have, and is the new file or directory a peer on
   it (O1)?
2. Is the file general to the package, or does it belong to one member (O2,
   O3, O5)?
3. Who imports it, and in which direction (O6)? List the importers; include
   imports inside functions, module names held in strings, and paths in
   staged file lists.
4. Do its package, its data directory, and its category agree (O7)?
5. Is this its final place (O9)? If not, name the exception and the change
   that removes it.

A move changes names only. Check it against the commit before the move: the
import graph is the old graph under the name map, every module name in a
string and every path string still resolves, a path that a moved file builds
from its own location names the same target, no old name remains outside
historical records, and the unit-test outcomes are equal. A definition that
changes files, or a call that changes sides, is a separate commit from the
move.

## Worked Example

The reorganization of `frontier/profiling/`. Each change adds its part.

**A model directory at the category level.** A `step5/` directory sat in
`frontier/profiling/` beside `linear_op`, `attention`, and `moe`. That level
is divided by input category and `step5` is a model, so the directory could
not stay (question 1, O1). Its files were placed one by one:

| Files | Answers | Place |
| --- | --- | --- |
| `main.py`, `inputs.py`, `replay.py`, `rows.py`, `scopes.py`, `timing.py`, `vllm_wrapper.py` | the producer of one operator family, `step5_attention`; seven files of one member (O3); the runtime imports `rows.py`, which loads without `torch` (O6 c) | `frontier/profiling/attention/step5_attn/` |
| `device_activity.py` | a trace parser that the attention producer and the MoE producer both call (O5); its two Step-5 scope names became arguments | `frontier/profiling/common/trace/` |
| `job.py`, the input plans, the usage note | stage and launch one model's measurement (O8) | `tests/comparison/step5_profiling/` |

The same change moved the other campaign code out of the package: the two
Step-5 job modules of `common` and `linear_op`, three probes of `collectives`
that write no simulator input, and two analysis modules of `attention`. The
three decode-sequence files stayed in `collectives`, because they are modes of
the collectives benchmark that import it and are imported by it (O3). They got
the prefix `step5_`, because they measure one model's decode sequence.

A moved tool that runs on a GPU worker is started by its path, and a moved
file of another `tests/` directory is loaded by its path: `tests` is not a
package, and a worker image may install its own `tests` package. A table
builder that the missing-input message names keeps its command line in
`frontier/profiling/`, so that message never points at a `tests/` script.

**Several families at one level, and producers outside their category.**
`frontier/profiling/attention/` held the files of three producers and of the
shared trace readers side by side,
`gdn/` sat beside `attention/`, and the kernel-gap and engine-step producers sat at
the category level although neither names a category (questions 1, 2 and 4).

| Files | Answers | Place |
| --- | --- | --- |
| the eight modules, the backends, and the two guides of the standard attention producer | one producer with its own method, one standalone kernel call per row; no other producer imports them (O3). `main.py` stays at the first level as the package's entry, so its command keeps its name (O2) | `frontier/profiling/attention/standalone/` |
| the six `dsa_*` files | the producer of the family `dsa_attention` (O3, O4) | `frontier/profiling/attention/dsa/` |
| the four `dsv4_attention_*` files, `dsv4_graph_replay_runner.py`, `dsv4_replay_rows.py` | the producer of the family `deepseek_v4_attention`; the directory tells the operator from the model (O4) | `frontier/profiling/attention/dsv4_attn/` |
| `gdn/` | `gated_delta_net` is a registered attention family, and its table is validated as an attention table (O1) | `frontier/profiling/attention/gdn/` |
| `graph_capture.py`, `graph_replay_trace.py`, `dsa_kernel_trace.py` | trace readers that several producers and two overhead packages call (O5); the last one lost its `dsa_` prefix, because two families use it | `frontier/profiling/common/trace/` |
| `kernel_gap/` | an input of the `other_overhead` category (O7) | `frontier/profiling/other_overhead/kernel_gap/` |
| the engine-step producer and `attention/dsv4_step_scopes.py` | the device operators that run once per engine step outside the model forward: an `other_overhead` input, named by its content and not by the engine object it calls (O4, O7). The three files keep the `dsv4_` prefix and stay flat, because a model is not a member (O1) | `frontier/profiling/other_overhead/engine_step_ops/` |
| the PP stage-boundary modules at the first level of `other_overhead/` | one member among three (O2, O3) | `frontier/profiling/other_overhead/pp_stage_boundary/` |

The kernel-gap and engine-step producers write their tables under `other_overhead/<device>/<model>/`. The builder and predictor share the names and columns in `other_overhead/engine_step_ops/schema.py`; the runtime owns the coordinate functions.

One moved file built a path from its own location; one directory deeper,
`parents[4]` named a directory that does not exist, and nothing failed at
import. The anchor check of a move finds such lines.

**Two shared packages, and code in package files.** A `utils/` package sat in
`frontier/profiling/` beside `common/`. Its package file held the helpers of
several producers, so it imported `common`, `collectives`, and the standard
attention producer, and each of them imported it back (questions 2 and 3). The
definitions were placed one by one, by their users:

| Definitions | Answers | Place |
| --- | --- | --- |
| the profile methods, their platform rule, and the measurement type each one exports | the producers of three categories and three `common` modules read them (O5) | `frontier/profiling/common/profile_method.py` |
| the two builders of a table's output path | the producers of four categories call them (O5) | `frontier/profiling/common/output_paths.py` |
| the token-count grid and the position indices | the linear-op, MoE, and kernel-gap producers call them (O5) | `frontier/profiling/common/token_grids.py` |
| the input grids of attention profiling | one user, the standard attention producer, whose input type they build (O3) | `frontier/profiling/attention/standalone/input_grids.py` |
| the size grid and the inputs of the collectives benchmark | one user, in the file that defines the input type (O3) | `frontier/profiling/collectives/collectives_input.py` |
| the batch-size grid of CPU-overhead profiling | one user (O3) | `frontier/profiling/cpu_overhead/planning.py` |
| `confirmation.py`, `singleton.py` | shared by several producers, or used by a `common` module (O5) | `frontier/profiling/common/` |
| `record_function_tracer.py` | a trace reader that three categories call (O5) | `frontier/profiling/common/trace/` |
| `replicated_ops.py` | one user, the linear-op producer (O3) | `frontier/profiling/linear_op/` |
| `OperationMetrics` of `common/constants.py` | only the backends of the standard attention producer use it (O3) | `frontier/profiling/attention/standalone/operation_metrics.py` |

Code without any user was deleted instead of placed. Seven package files
held code. Six held only re-exports, and each importer now names the
defining module. The seventh held the backend selection of the standard
attention producer, which became
`frontier/profiling/attention/standalone/backends/factory.py` (O10).

## Recorded Exceptions

Each row is a known difference between the tree and the rules. A change that
removes one deletes its row in the same commit; a change that adds one needs
the user's decision.

| Rule | Exception | Reason | Removed by |
| --- | --- | --- | --- |
| O6 (d) | `frontier/profiling/attention/dsv4_attn/replay_records.py`, `frontier/profiling/moe/main.py`, and `frontier/profiling/moe/moe_wrapper.py` each import one function of the runtime predictor | the profiler reuses the runtime's feature code | open |
| O1 | `frontier/profiling/collectives/nixl_kv_read_benchmark.py` measures a KV-cache transfer inside the collectives package; `frontier/profiling/experimental/sglang` is divided by engine; `frontier/profiling/migrate_csv_metadata.py` sits at the top level | one file each, no member package to hold them | open |
| O5 | `frontier/profiling/common/utils.py` holds helpers of several producers that need `torch` | not yet split by user | open |
| all | the packages under `frontier/` other than `frontier/profiling/` have not been checked against these rules | out of the first reorganization's scope | a later reorganization with its own design |
