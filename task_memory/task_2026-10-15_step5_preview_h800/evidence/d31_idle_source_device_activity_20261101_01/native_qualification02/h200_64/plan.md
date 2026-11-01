# CPU-local qualification plan

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Define immutable input-to-candidate chain. |

1. Verify clean source and copied raw CSV/input/native receipts (72 train, 144 heldout physical cells; 20 paired samples each).
2. Run existing selected-versus-raw analysis under the unchanged device policy and R2.
3. Retain only physical frames with every applicable operator admitted; export every native field unchanged.
4. Run the standard default-pandas consumer, then candidate fit and original heldout evaluation.
5. Verify exact policy/std, configured role, physical/live gate distinction, native source/target/count/cache identity, train isolation and errors; locate and query former cause-A keys where exact retained evidence permits.
6. Archive compact evidence and a numerical report. No runtime/pricing promotion; numerical acceptance pending primary/analyzer.

Dependency: 1 -> 2 -> 3 -> 4 -> 5 -> 6. Local read-only evidence lookup can run alongside analysis. Acceptance is evidence completeness, not an assumed numerical pass. All subprocesses use the requested Python with `-B`, single-thread BLAS/OMP and 30 GiB virtual memory limit; logs/cache/TMPDIR remain under `/data/ycfeng/tmp`.
