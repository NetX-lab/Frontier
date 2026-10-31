"""Explain retained rejected count vectors using cache metadata, without querying support."""
from review_common import *

metrics = read(OUT / 'numerical_metrics.json')
preparation = read(OUT / 'preparation_metrics.json')
frozen_vectors = {(item['moe_input_id'],rank['rank']):rank['ordered_counts']
    for item in preparation['heldout_count_vectors'] for rank in item['ranks']}
audits = {(r['operator'],r['layer'],r['width']):r for r in metrics['cache_audits']}
rejections = []
for row in metrics['unsupported_rows']:
    audit = audits[part_key(row)]
    path = ANALYSIS / 'KERNEL_ONLY/cache' / f"{row['operator']}_{audit['model_hash']}.pkl"
    with path.open('rb') as stream:
        model = pickle.load(stream)
    assert sha(path) == audit['model_sha256']
    domain = set(model._frontier_moe_curve_support._domain.observations)
    counts = tuple(frozen_vectors[row['moe_input_id'],row['moe_ep_rank']])
    dimensions = model._frontier_moe_curve_support._dimensions
    values = features(counts,row['gathered_physical_rows'],dimensions['hidden_dim'],
                      dimensions['expert_hidden_dim'],dimensions['router_topk'])
    feature_key = tuple(float(values[name]) for name in model._frontier_feature_names)
    # Nonnegative convex combinations can have zero coordinates only when every
    # selected training vector is zero at those coordinates.
    zero_coordinates = [i for i,x in enumerate(counts) if x == 0]
    eligible = [vector for vector in domain if all(vector[i] == 0 for i in zero_coordinates)]
    eligible_maximum_sum = max((sum(vector) for vector in eligible),default=None)
    witness = dict(zero_coordinate_indices=zero_coordinates,eligible_training_vectors=len(eligible),
        maximum_total_over_zero_compatible_training_vectors=eligible_maximum_sum,
        query_total=sum(counts),
        proves_outside_nonnegative_convex_hull=not eligible or eligible_maximum_sum < sum(counts))
    rejections.append(dict(**row,ordered_counts=list(counts),ordered_counts_seen=counts in domain,
        histogram_seen=tuple(sorted(counts)) in {tuple(sorted(x)) for x in domain},
        exact_feature_key_present=feature_key in model._frontier_exact_lookup,
        convex_combination_witness=witness))

groups = defaultdict(list)
for row in metrics['candidate_rows']:
    if not row['histogram_seen']:
        groups[row['gathered_physical_rows'],row['moe_ep_rank'],row['moe_layer_ids']].append(row)
novel = []
for (width,rank,layer),rows in sorted(groups.items()):
    novel.append(dict(width=width,rank=rank,layer=layer,observations=len(rows),
        supported=sum(row['domain_membership']=='inside' for row in rows),
        qualified=sum(row['observation_admitted'] for row in rows),
        minimum_relative_error=min(row['recomputed_relative_error'] for row in rows),
        maximum_relative_error=max(row['recomputed_relative_error'] for row in rows),
        count_mismatches=sum(row['actual_kernel_count']!=row['predicted_kernel_count'] for row in rows),
        ordered_counts=rows[0]['ordered_counts']))
metrics['rejected_count_scope'] = rejections
metrics['genuinely_unseen_histogram_groups'] = novel
metrics['claim_scope'] = dict(finite_fit_review_complete=True,source_support_review_complete=False,
    support_status_observed='CHECKING_SUPPORT',support_started_at_utc='2026-10-31T09:04:48.340615+00:00',
    unsupported_qualified_rows=len(rejections),
    unsupported_are_new_histograms=any(not row['histogram_seen'] for row in rejections),
    supported_new_histograms=3,supported_new_histogram_observations=12,
    all_supported_error_maximum_includes_unqualified=True,
    whole_input_coverage_established=False,canonical_position_schedule_coverage=False,
    price_publication=False,routing_switch=False,dispatch_scope_validation=False,clean_GE_acceptance=False,
    retained_prior_prefill_missing_keys=4,l2_gaps_retained=True)
dump('numerical_metrics.json',metrics)
print(json.dumps(dict(rejected_count_scope=rejections,genuinely_unseen_histogram_groups=novel),indent=2))
