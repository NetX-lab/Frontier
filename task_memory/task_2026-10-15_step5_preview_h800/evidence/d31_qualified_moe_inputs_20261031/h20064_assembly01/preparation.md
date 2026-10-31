H20064 DECODE whole-frame assembly: prepared for parent review

Status: PREPARED_NOT_EXPORTED. Only prepare_assembly.py was executed; it completed with exit 0. All three scripts pass syntax checks. Existing raw CSVs were only opened for their headers, with file sizes checked against the collection receipts. No profiling, fitting, support query, export, consumer run or raw deletion occurred. Original model caches were read only to preserve their complete measurement and selected-layer identities; they were not queried.

The target is the standard gzip-compressed CSV at:
`/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h200_64/decode/moe_kernel_only.csv.gz`.
It does not exist yet. No field or native generation is synthesized or relabeled.

| Source | Candidate frames | Retained frames | Rejected frames | Retained operator observations | Qualified observations removed by whole-frame selection |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, widths 4/8/16/32/96/128 | 9360 | 9061 | 299 | 10164 | 452 |
| New width64 | 2448 | 2370 | 78 | 2655 | 122 |
| Combined | 11808 | 11431 | 377 | 12819 | 574 |

All 2160 old width64 physical frames are excluded, including 2034 that would individually satisfy whole-frame selection. The seven old width64 operator partitions are replaced completely by the seven new partitions. The combined input has 49 nonempty partitions: 42 old non64 and seven new64. Both raw files have the same 98 columns. The complete applicable operator set is verified for every physical source/gathered frame before applying conjunction of the original quality verdicts.

manifest.json maps each selected partition to its exact source analysis, complete measurement_identity, cached selected-layer identity, baseline cache path/hash, and its own frozen training and heldout JSONs. The heldout prediction artifact and explicit physical cell keys are also recorded. This preserves 1176 evaluation rows, including 31 original quality rejections, without copying timing values between generations. Original width64 evaluation rows are not paired with new width64 models. The full original source reports remain available; quality_failures.json additionally retains all 528 training and 45 heldout rejection records across both generations, including the replaced old width64 failures. These are original verdicts, not a new raw quality audit.

The exporter reuses cell identity and field-sequence digest functions from the existing export_qualified_frames01.py. It verifies pinned compact inputs, streams each original raw file once, checks its complete SHA256 and inventory, writes only selected frames with all original field strings, and verifies the written field sequence by reading the gzip output. It retains incomplete output on failure and does not emit a successful receipt until field/inventory/hash checks pass. It creates a receipt compatible with the unchanged existing consumer verifier. There is no single combined run_id or generation override.

The minimal consumer route is unchanged:
`verify_consumer01.py <combined CSV>` uses pandas.read_csv, position_moe_operator_facts, filter_moe_operator_rows, select_moe_operator_features, and step5_operator_training_rows. Existing operator-curves grouping includes gathered width, so each selected partition belongs to only one generation before the production identity check. verify_partition_identity.py then compares the resulting 49 partition counts and complete identity hashes with the manifest. It only consumes the existing verification result; it does not fit or query models. Current typed-contract checks remain in the existing verifier; baseline cached layer identities are preserved for later model/evaluation binding.

Future command arrays and the exact runtime/PYTHONPATH/memory limit are in preparation.json. After parent review, the sequence is export_assembly.py -> existing verify_consumer01.py -> verify_partition_identity.py, with each log retained. The exporter and identity check refuse to overwrite completed outputs. The parent owns authorization and execution of that sequence; no automatic consumer or fit runner was added.

This preparation demonstrates source selection and identity mapping only. It does not demonstrate model support, equality of timing estimates, heldout accuracy, actual position-priced schedule coverage or E2E admission. The 574 additionally excluded qualified observations require exact observation/cache checks before any model reuse, and appropriate fresh model evidence when changed. Parent owns the separate five-qualified-input fits and the existing affected-support run. Raw preservation, original CV exclusions, source96/PREFILL/L2 limitations and D31.10 remain unchanged.
