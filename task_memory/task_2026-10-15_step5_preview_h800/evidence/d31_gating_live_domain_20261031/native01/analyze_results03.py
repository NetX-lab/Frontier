"""Report all finite diagnostic comparisons without admitting a price or domain."""
from pathlib import Path
import json
root=Path('/data/ycfeng/tmp/d31_gating_live_domain_20261031_01')
result=json.loads((root/'results03.json').read_text())
plan=json.loads((root/'experiment_plan.json').read_text())
reference=json.loads((root/'physical_row_reference01.json').read_text())
assert result['all_34_traces_reconciled']
rows=result['observations'];by_name={r['name']:r for r in rows}
assert len(rows)==len(by_name)==34
references={p['partition']:p for p in reference['partitions']}
paired=[];repetitions=[];evaluations=[];identities=[]
def error(predicted, actual):
    return dict(predicted_ms=predicted,actual_ms=actual,absolute_error_ms=abs(predicted-actual),
                signed_error_ms=predicted-actual,relative_error=(predicted/actual-1) if actual else None)
for part in plan['partitions']:
    key=part['name'];members=[r for r in rows if r['partition']==key]
    fields=list(members[0]['measurement_identity'])
    unequal=[field for field in fields if len({r['measurement_identity'][field] for r in members})!=1]
    signatures={json.dumps([(k['name'],k['grid'],k['block']) for k in s['kernels']],sort_keys=True)
                for r in members for s in r['gating_samples']}
    geometry_complete=all(k['grid'] is not None and k['block'] is not None for r in members for s in r['gating_samples'] for k in s['kernels'])
    identities.append(dict(partition=key,calls=len(members),unequal_identity_fields=unequal,
        normalized_native_binding_equal=all(r['native_binding_equal'] for r in members),
        single_kernel_signature=len(signatures)==1,geometry_complete=geometry_complete,
        fixed_weights=all(r['fixed_weights'] for r in members),fixed_hidden=all(r['fixed_hidden'] for r in members),
        controlled_output_equal=all(r['output_equal'] for r in members if r['controlled']),
        kernel_signatures=[json.loads(s) for s in sorted(signatures)]))
    for target in part['targets']:
        for order in ('forward','reverse'):
            control=by_name[f"{order}_{key}_live{part['control']['live_rows']}"]
            actual=by_name[f"{order}_{key}_live{target['live_rows']}"]
            paired.append(dict(partition=key,order=order,live_rows=target['live_rows'],
                target_cv=actual['statistics']['cv'],control_cv=control['statistics']['cv'],
                both_quality_pass=control['quality_pass'] and actual['quality_pass'],
                **error(actual['statistics']['median'],control['statistics']['median'])))
        native=by_name[f"evaluation_{key}_live{target['live_rows']}"]
        baseline=references[key]
        evaluations.append(dict(partition=key,live_rows=target['live_rows'],input_id=target['input_id'],
            source_lane=target['source_lane'],training_rows=baseline['training_rows'],cv=native['statistics']['cv'],
            quality_pass=native['quality_pass'],predicted_kernel_count=baseline['kernel_count'],
            actual_kernel_count=native['kernel_count'],**error(baseline['predicted_ms'],native['statistics']['median'])))
    for selected in [part['control'],*part['targets']]:
        first=by_name[f"forward_{key}_live{selected['live_rows']}"]
        second=by_name[f"reverse_{key}_live{selected['live_rows']}"]
        repetitions.append(dict(partition=key,live_rows=selected['live_rows'],
            both_quality_pass=first['quality_pass'] and second['quality_pass'],
            **error(second['statistics']['median'],first['statistics']['median'])))
checks=dict(native_binding=all(x['normalized_native_binding_equal'] for x in identities),
    within_partition_recorded_identity=all(not x['unequal_identity_fields'] for x in identities),
    same_kernel_dispatch=all(x['single_kernel_signature'] and x['geometry_complete'] for x in identities),
    fixed_inputs_and_weights=all(x['fixed_weights'] and x['fixed_hidden'] for x in identities),
    controlled_output_equal=all(x['controlled_output_equal'] for x in identities))
out=dict(status='FINITE_DIAGNOSTIC_ANALYZED_NOT_ADMITTED',missing_producer_columns=result['missing_producer_columns'],
    identity_limit=result['identity_limit'],checks=checks,partitions=identities,
    quality=dict(all_pass=sum(r['quality_pass'] for r in rows),all_count=len(rows),
                 controlled_pass=sum(r['quality_pass'] for r in rows if r['controlled']),controlled_count=26,
                 evaluation_pass=sum(r['quality_pass'] for r in rows if not r['controlled']),evaluation_count=8),
    paired_targets_vs_controls=paired,reverse_vs_forward=repetitions,evaluation_predictions=evaluations,
    failed_quality_calls=[dict(name=r['name'],cv=r['statistics']['cv']) for r in rows if not r['quality_pass']],
    physical_reference_rule=reference['rule'],original_fits_changed=False,price_publication=False,routing_switch=False,
    original_cv_cause='UNKNOWN',general_latency_invariance='NOT_ESTABLISHED')
(root/'outcome03.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(checks=checks,quality=out['quality'],failed=out['failed_quality_calls']),indent=2))
for row in evaluations:
 print('EVALUATION',row['partition'],row['live_rows'],'CV',round(row['cv']*100,3),'error%',round(row['relative_error']*100,3),'pass',row['quality_pass'])
