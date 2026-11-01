# Prepared recovery manifest04

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Freeze the verified current-origin preparation and retain byte-identical small artifacts. |

Task ID: `D31.11-current-cache-recovery-prepare04`.

Status: **PREPARED, NOT LAUNCHED**. Primary independent acceptance is still required.

Scratch root: `/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04`.
Origin root: `/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01`.
Source: clean `604385e0447c5d8bbe177ca941439f8b5b8b9a93`; submodule `3dac53c544e546574cb6e8078cd14053d0916113`.

| Artifact in scratch root | SHA-256 |
| --- | --- |
| `run_recovery_init01.py` | `f3081930d4848283cd12d2648e0c1dc3fa5059e386c310ceed88eb7eed6af126` |
| `observe_runtime01.py` | `e57b34fdf9974b4015b25620c825e4e044c3b1c1831e23a080d3becde9ba64f5` |
| `frozen_manifest02.json` | `78e637ad3cef215df9ad2ea603cfb07cb26107f40932457213cd86570ee0aa12` |
| `preflight_pins04.json` | `8cd0b840a49c1f032a14cbd2e065a6b1569149fb2770ac95a86e813ed3686a06` |

The entry pins `preflight_pins04.json`; that file pins the fresh frozen manifest, current startup telemetry, accepted current audit, current original entry/frozen record, decision04, and each case's original external terminal, launch, native state, actual/source commands, options, completed calls and log. The fresh frozen manifest pins the new seed manifests/commands/options and unchanged observer. The entry's SHA is retained separately in this manifest and the verification result, avoiding a circular hash.

| Case | Prepared 181-element command SHA | Unchanged options SHA | Audited seeds / bytes |
| --- | --- | --- | --- |
| H20032 | `4ca89567d5627ebca397f2abfd67c3d02eacdbc462736d0664eee2c0fd668f35` | `789383ed9b1a708573f0d479287ed5df5832aebeb5db54a28a36fac3bb55e7d9` | 143 / 95,810,338 |
| H20064 | `2b7688d1b3c3afa2e6b46c7e8ac8f84d92d69d6570b854e3dd2165b53b972079` | `afc3db7759ff0fea14b4d00f878da05fabefaa0b1e328d84a61d00e9e4636d15` | 143 / 95,244,565 |

Only command values118/120 change. All profiling paths, 179 other elements, options bytes, source and model hash behavior remain unchanged. Each seed manifest exactly selects the current audit's143 names/sizes/SHA and66 nominal pairs (53 MoE,13 generic). No pickle was read or copied during preparation/verification. The original copy loop verifies source/destination SHA only at actual primary launch.

## Retained artifacts

- `prepared_snapshot04/`: byte-identical snapshot of13 scratch scripts/JSON/options/commands,230,641 bytes total; no model or launcher file.
- `prepared_artifact_sha_index04.json`: complete source/snapshot paths, sizes and SHA.
- `entry_diff04.patch`: explicit new-entry diff against the current origin entry.
- `verification04/result04.json`:16 PASS/0 FAIL, real current terminal/process checks and controlled new-boundary faults; SHA `73956be2a45d9310aeb1c8271ffe7f5039659a988996747e221e4312445af4b4`.
- `launch_commands04.json` in scratch and snapshot: exact primary-only NOT-RUN commands. It reuses the current init-only supervisor with root-string substitution only; no new launcher exists.

Both scratch `<case>/normal_init02` and `<case>/runtime01` directories remained absent at verification and retention. The observer is prepared, not auto-chained. Actual normal completion, final cache consistency, seeded refit zero, actual coverage, routing and clean G/E are not established here.
