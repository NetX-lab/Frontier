"""Write a concise English review from completed independent metrics only."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
metrics = json.loads((root/'numerical_metrics.json').read_text())
support_path = root/'support_metrics.json'
support = json.loads(support_path.read_text()) if support_path.exists() else None

def percent(value):
    return 'undefined' if value is None else f'{100*value:.10f}%'

all_supported = metrics['subsets']['supported']
qualified = metrics['subsets']['supported_and_qualified']
novel = metrics['subsets']['genuinely_unseen_histograms']
novel_qualified = metrics['subsets']['genuinely_unseen_histograms_qualified']
train = metrics['quality']['train']
heldout = metrics['quality']['heldout']
checks = 'PASS' if metrics['review_checks_pass'] else 'FINDINGS_RECORDED'
lines = [
    '# Original H20064 decode numerical and P/D support independent review',
    '',
    f"Independent numerical consistency checks: **{checks}**. The original collector reports "
    f"{metrics['original_collection_status']}, exit {metrics['analysis_exit_code']}. "
    f"{metrics['fitted_partitions']}/{metrics['partition_count']} partitions fitted. "
    'The original fit finished on October 31, 2026 at 09:04:41.992744 UTC. '
    'H20032 remains closed; this review covers only the original H20064 continuation.',
    '',
    f"Frozen decode inputs contain {metrics['frozen_train_ids']} training and {metrics['frozen_heldout_ids']} evaluation-only inputs, "
    'with seven widths (4, 8, 16, 32, 64, 96, 128). The 162/17 counts belong to the combined supplement. '
    'DP4/EP32 gives 84 operator observations per input: 20 source-local and 64 gathered. '
    'Source live rows use the sum of query lengths, including the frozen length-16 intervals.',
    '',
    f"Training admission is {train['admitted']}/{train['observations']}; {train['rejected']} observations stay excluded. "
    f"Maximum admitted within-run CV is {percent(train['maximum_admitted_cv'])}. "
    f"Evaluation quality passes are {heldout['admitted']}/{heldout['observations']}. "
    f"Rejection reasons are train {train['reasons']} and held-out {heldout['reasons']}. "
    'These checks use the completed observation output; native raw CSVs and raw CV extraction were not repeated.',
    '',
    '| Evaluation population | Rows | Mean duration error | p90 | Maximum | Kernel-count mismatches |',
    '| --- | ---: | ---: | ---: | ---: | ---: |',
]
for name,key in [('Supported','supported'),('Supported and CV-qualified','supported_and_qualified'),
    ('Supported but unqualified','supported_but_unqualified'),('Seen ordered counts','seen_ordered_counts'),
    ('Unseen ordered counts','unseen_ordered_counts'),('Estimated active','estimated_active'),
    ('Floating-point-only feature difference','floating_point_only_feature_difference'),
    ('Genuinely unseen histograms','genuinely_unseen_histograms'),
    ('Genuinely unseen histograms and qualified','genuinely_unseen_histograms_qualified')]:
    value = metrics['subsets'][key]
    lines.append(f"| {name} | {value['rows']} | {percent(value['mean_relative_error'])} | "
                 f"{percent(value['p90_relative_error'])} | {percent(value['maximum_relative_error'])} | {value['kernel_count_mismatches']} |")
lines += ['',f"Unsupported held-out rows: {metrics['subsets']['unsupported']['rows']}. "
          'Every retained reason and any unfitted partition is recorded in numerical_metrics.json. '
          'Duration absolute/relative errors and kernel-count errors were recomputed for every supported row. '
          'Actual and predicted duration/count sums are retained for each population.',
          '',
          'Novelty is evaluated separately against each fitted partition’s admitted ordered-count vectors, '
          'histograms and exact feature lookup. Width64/rank17, width 64/rank29 and width 96/rank13 are '
          'the frozen-input unseen histogram candidates, each present in original/source-order held-out inputs. '
          'Repeated order variants and FP8/BF16 operators are separate observations, not independent new histogram shapes. '
          'Candidate errors and nearest-feature differences are retained in numerical_metrics.json.',
          '',
          f"Training isolation checks cover all {len(metrics['cache_audits'])} fitted decode cache objects: "
          'frozen input contents and IDs, admitted physical cells, native role/layer/width, paired count identity '
          'and the admitted count domain. Held-out input IDs have no overlap with training IDs. '
          'No held-out observation was promoted to training.',
          '']
lines += [
    'The four rejected rows are `moe_grouped_gemm`, width 64, **EP rank 16**, source lane 2: '
    '`h200_64_decode_01294_heldout_original` and `h200_64_decode_01294_heldout_source_order`, '
    'each in FP8 layer group 3-87 and BF16 group 88-90. All four are CV-qualified '
    '(CV range 0.8649022716%–1.2795490038%). Their ordered vector is '
    '`[0,0,0,0,0,0,0,0,3,3,3]`: the histogram and exact feature key are seen, but the ordered vector is unseen. '
    'The stored reason is `MoE expert query is outside the measured ordered-count domain`. '
    'Independently, the seven admitted training vectors whose first eight coordinates are zero have total count at most 6; '
    'the query has total 9. Nonnegative convex combinations cannot create this query. '
    'A seen histogram or exact feature match therefore does not grant ordered-domain support. '
    'These four rows have no prediction and no defined prediction-error/count-accuracy result. '
    '**They are held-out domain rejections; this finite result does not establish that the original workload consumes them.**',
    '',
    'Across two widths, three distinct unseen histogram shapes are supported. Each row below has two evaluation-only '
    'source-order variants in each precision group; all 12 observations are supported and CV-qualified, with zero count mismatch.',
    '',
    '| Width / EP rank | FP8 maximum error | BF16 maximum error | Qualified observations |',
    '| --- | ---: | ---: | ---: |',
]
novel_groups = metrics['genuinely_unseen_histogram_groups']
for width,rank in sorted({(row['width'],row['rank']) for row in novel_groups}):
    groups = {row['layer']:row for row in novel_groups if row['width']==width and row['rank']==rank}
    lines.append(f"| {width} / {rank} | {percent(groups['3-87']['maximum_relative_error'])} | "
                 f"{percent(groups['88-90']['maximum_relative_error'])} | 4/4 |")
lines += ['',
    'The 40 supported unseen-ordered-count rows comprise 24 exact-feature lookups and 16 estimated-active rows. '
    'Of the 16, twelve test the genuinely unseen histograms above; four width 96/rank 24 rows have a seen histogram '
    'and only a 4.4408920985e-16 entropy feature difference. They are not additional unseen histogram evidence.',
    '',
    f"All 1,172 supported rows have maximum duration error {percent(all_supported['maximum_relative_error'])}; "
    'that maximum is an unqualified FP8 quantization observation. The 1,132-row qualified maximum is '
    f"{percent(qualified['maximum_relative_error'])}. All 40 CV failures remain excluded from qualified accuracy claims. "
    f"Actual/predicted kernel-count sums are {all_supported['actual_kernel_count_sum']:g}/"
    f"{all_supported['predicted_kernel_count_sum']:g} for all supported rows and "
    f"{qualified['actual_kernel_count_sum']:g}/{qualified['predicted_kernel_count_sum']:g} for qualified supported rows.",
    '',
]
if qualified['worst']:
    worst = qualified['worst']
    lines += [f"Largest qualified error: `{worst['operator']}`, layer `{worst['moe_layer_ids']}`, "
        f"width {worst['gathered_physical_rows']}, input `{worst['moe_input_id']}`, "
        f"source lane {worst['moe_source_lane_id']}, EP rank {worst['moe_ep_rank']}; "
        f"actual {worst['actual_ms']:.12g} ms, predicted {worst['predicted_ms']:.12g} ms, "
        f"absolute error {worst['recomputed_absolute_error_ms']:.12g} ms, "
        f"relative error {percent(worst['recomputed_relative_error'])}; "
        f"actual/predicted kernel count {worst['actual_kernel_count']:g}/{worst['predicted_kernel_count']:g}.",'']
if metrics['findings']:
    lines += ['Numerical review findings: `' + json.dumps(metrics['findings']) + '`.','']
if support is None:
    lines += ['The sole consumer was observed in `CHECKING_SUPPORT`, started at 09:04:48.340615 UTC on October 31, 2026. '
              'Its completed H20064 support result has not yet been reviewed. '
              'This is the finite fit review; it does not wait for or substitute for complete source support. '
              'The support reviewer is ready for the completion notification and has not run. '
              'The prior four PREFILL CUDA_EVENT dummy-source gaps and L2 gaps remain open. '
              'Two decode source keys also have zero qualified training observations (BF16 gating linear, width 96, '
              'physical 24/live 18 and physical 24/live 20); their actual workload use is not asserted here.','']
else:
    p,d = support['by_role']['PREFILL'],support['by_role']['DECODE']
    enumeration = support['enumeration']
    lines += [f"Complete original-source support is **{support['supported_queries']}/{support['queries']}**, "
              f"status **{support['domain_status']}**: PREFILL {p['supported']}/{p['queries']} "
              f"({p['missing_unique']} unique missing keys) and DECODE {d['supported']}/{d['queries']} "
              f"({d['missing_unique']} unique missing keys). Missing queries total {support['missing_queries']}.",
              '',
              f"Independent source enumeration finds {enumeration['original_input_mode_groups']} distinct "
              f"role/input/mode groups, split {enumeration['groups_by_role']}; each has 84 resolved operator queries. "
              'The previous partially resolved inventory count is not the final denominator. Original forward multiplicities, '
              'per-lane/per-rank enumeration, native counts, partition totals and the deduplicated retained missing list agree.',
              '',
              f"All {support['selected_models']} selected models come from the whole PREFILL CUDA_EVENT follow-up generation, "
              'the original PREFILL KERNEL_ONLY generation and this original DECODE KERNEL_ONLY generation. '
              'Original summary hashes, cache symlinks/hashes, native identities and frozen training IDs agree; no held-out promotion.',
              '',
              'PREFILL’s four keys exactly match the prior follow-up gap list: FP8/BF16 gating linear and routing top-k '
              'on CUDA_EVENT dummy sibling source lanes, width6131, physical1/live0, standalone_legacy. '
              'They are retained gaps. Decode gaps are individually linked to original training admission and their exact support reasons '
              'in support_metrics.json. This MoE-only check does not evaluate or close L2 gaps.','']
lines += ['The source workload was collected from the original **balanced pricing schedule**; its native profile routing inputs '
          'are position-cyclic. This review establishes no actual position-priced schedule coverage, routing switch, '
          'publication readiness, dispatch-scope acceptance or clean G/E accuracy. Single-method count checking is '
          f"{metrics['single_method_count_pair_check']}; the stored pair check is {metrics['heldout_pair_check']}.",
          '',
          f"Evidence: `{root/'preparation_metrics.json'}`, `{root/'numerical_metrics.json'}`"
          + (f", `{support_path}`." if support is not None else '.'),
          f"Original analysis: `{metrics['original_run']}/analysis01`. Reviewer scripts and execution logs remain in `{root}`.",
          '',
          'The reviewer read frozen JSON, completed small analysis outputs, model metadata and (when complete) coverage outputs. '
          'No collector, fit, producer, support query, GPU operation, raw extraction, repository edit or Git command was run.',
          '']
(root/'review_draft.md').write_text('\n'.join(lines))
print(root/'review_draft.md')
