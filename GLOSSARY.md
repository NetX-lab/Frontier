# Frontier

Frontier is a discrete-event simulator of LLM serving deployments. It predicts request latency and throughput, and is calibrated against native vLLM runs.

## Language

### Deployment

**Replica**:
One complete GPU pod that serves requests as one unit, with its own tensor, data, expert, and pipeline parallel groups.
_Avoid_: serving group, instance, engine

**DP lane**:
One data-parallel request owner inside a Replica; every request belongs to exactly one DP lane.
_Avoid_: DP rank (when request ownership is meant)

### Versions

**vLLM version label**:
The name of one vLLM release or fork that Frontier simulates, written as its official image tag, such as `v0.10.2`, `v0.28.0` or `step-5-preview`.
_Avoid_: runtime version, engine version, backbone version

**Version table**:
The single list of simulated vLLM versions. Each entry names the installed engine version it corresponds to, the behavior variant it uses for each version-dependent component, and the default and allowed values of each version-dependent setting.
_Avoid_: version config, version map

**Behavior variant**:
One implementation of a serving-engine behavior that differs between vLLM versions, such as the rule that decides when DP lanes start their forward pass. A version selects its variants by name.
_Avoid_: version branch, policy version, mode

**Version data directory**:
The directory that holds the measured inputs of one vLLM version. Runs of that version read their default inputs only from it.
_Avoid_: profile root (unqualified)

### Ground truth

**Native run**:
A real vLLM serving run on GPUs whose measurements are the ground truth Frontier is compared with.
_Avoid_: real run, truth run

**Dummy-weight native run**:
A native run whose model weights are randomly initialized instead of loaded from a checkpoint, while the full model structure, kernels, communication, and memory allocation still execute.
_Avoid_: dummy run, fake model

**DP dummy forward**:
The forward pass an idle DP lane executes so that its expert-parallel peers can complete their collectives.
_Avoid_: dummy batch, idle forward

**Dummy timing mode**:
Frontier's fixed-time predictor mode, valid for structural tests only and never as calibration evidence.
_Avoid_: dummy mode (unqualified), dummy predictor

### Operator cost

**Operator work counts**:
The few physical counts that describe how much one operator call has to do, such as query tokens, key tokens read, query–key pairs and padded routed rows.
_Avoid_: features (when the physical quantity is meant)

**Roofline timing mode**:
A predictor mode in which each operator's time is the larger of its arithmetic work over the device's peak arithmetic rate and its bytes moved over the device's memory bandwidth. It uses no measured data and is an ideal estimate, never calibration evidence.
_Avoid_: analytical mode (that names a communication backend), theoretical mode

**Device peak rates**:
One GPU model's peak arithmetic rate per precision and its memory bandwidth, taken from vendor documentation.
_Avoid_: device speed, TFLOPS (unqualified)

### Evidence tiers

**Fixture replay**:
Re-running the accuracy gate on stored, already-normalized readings; it proves the tooling, not the simulator.

**Trace-conditioned cost replay**:
Predicting the cost of batches whose composition, shapes, and routing were taken from a native run.

**Controlled workflow replay**:
Driving Frontier with controlled arrivals and fixed timings to check one admission or lifetime rule.

**Predictive online E2E**:
A Frontier run that forms its own queues, batches, and completion times from a workload, model configuration, deployment, and an independently calibrated predictor bundle, with no input taken from the native run it is compared with.
_Avoid_: E2E (for any of the replay tiers)

### Metrics

**Internal TTFT**:
Time from a request becoming visible to the queue to the completion of its prefill.
_Avoid_: TTFT (unqualified) in PD scenarios

**Client TTFT**:
Time from client submission to the first token visible to the client, measured on one client clock.
_Avoid_: first-token latency

**Simulator wall time**:
Real-world host time spent executing the simulation event loop and writing its configured outputs, reported separately from initialization and full command time.
_Avoid_: simulated time, simulation latency, request latency

**Simulated time**:
Virtual clock time inside the modeled serving deployment, from which predicted request latency and throughput are computed.
_Avoid_: wall time, host time, runtime (unqualified)
