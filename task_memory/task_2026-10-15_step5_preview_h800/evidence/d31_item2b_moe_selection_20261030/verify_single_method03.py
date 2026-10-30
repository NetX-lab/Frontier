"""Verify explicit KERNEL_ONLY analysis by reusing completed native model caches."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

from tests.integration.step5_pd import moe_curve_analysis as analysis

ROOT=Path('/data/ycfeng/tmp/d31_moe_selection_20261030')
STAGE=Path('/data/ycfeng/tmp/step5_item2b_curves_20261029_04')
OLD=Path('/data/ycfeng/tmp/d31_item2b_analysis_20261029')
CACHE=OLD/'native01/KERNEL_ONLY/cache'
fixture=ROOT/'single_method03'
fixture.mkdir(exist_ok=False)
for split in ('train','heldout'):
    directory=fixture/'artifacts'/split/'moe/compute/h200/stepfun-ai/Step-5-Preview'
    directory.mkdir(parents=True)
    (directory/'moe_kernel_only.csv').symlink_to(STAGE/'ops/artifacts'/split/'moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv')

def hashes():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in CACHE.glob('*.pkl')}
before=hashes()
loads=[]
original=analysis.ExecutionTimePredictionModelManager._load_model_from_cache

def read_existing(self,name,model_hash):
    active=self._cache_dir
    self._cache_dir=str(CACHE)
    try:
        model=original(self,name,model_hash)
    finally:
        self._cache_dir=active
    loads.append(dict(name=name,model_hash=model_hash,cache_hit=model is not None))
    if model is None:
        raise AssertionError('Method-selection verification must not fit a new model')
    print('EXISTING_CACHE',name,model_hash,flush=True)
    return model
analysis.ExecutionTimePredictionModelManager._load_model_from_cache=read_existing
output=fixture/'output'
argv=[str(Path(analysis.__file__).resolve()),'--artifacts-root',str(fixture/'artifacts'),
    '--train-inputs',str(STAGE/'stage/profile_artifacts/moe_inputs.json'),
    '--heldout-inputs',str(STAGE/'stage/profile_artifacts/moe_inputs_heldout.json'),
    '--predictor-options','/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host.json',
    '--output-dir',str(output),'--device','h200','--attention-tp','8','--dp-size','4','--role','DECODE',
    '--expected-samples','20','--max-cv','0.05','--training-jobs','4','--methods','KERNEL_ONLY']
started=datetime.now(timezone.utc).isoformat()
sys.argv=argv
analysis.main()
summary=json.loads((output/'summary.json').read_text())
assert summary['measurement_methods']==['KERNEL_ONLY']
assert summary['paired_count_check']=='NOT_APPLICABLE_SINGLE_METHOD'
assert summary['paired_count_mismatches'] is None
assert summary['physical_csv_rows']==1152
assert summary['heldout_pair_rows']==0 and summary['heldout_pair_check']=='NOT_COLLECTED'
assert summary['heldout_nonexact_count_predictions']==16
assert summary['heldout_estimated_active_predictions']==16
assert len(summary['partitions'])==7 and all(part['fitted'] for part in summary['partitions'])
assert summary['heldout_predictions']==summary['heldout_inside']==336
assert all(row['cache_hit'] for row in loads) and len(loads)==14,loads
actual=pd.read_csv(output/'heldout_predictions.csv',float_precision='round_trip')
expected=pd.read_csv(OLD/'resume02/kernel_predictions.csv',float_precision='round_trip')
keys=['method','operator','moe_input_id','moe_layer_ids','moe_frame_scope','moe_source_lane_id','moe_ep_rank']
actual=actual.sort_values(keys).reset_index(drop=True)
expected=expected.sort_values(keys).reset_index(drop=True)
pd.testing.assert_frame_equal(actual,expected,check_exact=True)
assert hashes()==before
result=dict(status='PASS',purpose='EXPLICIT_METHOD_ENTRY_REGRESSION_ONLY',invocation=argv,
    started_at_utc=started,finished_at_utc=datetime.now(timezone.utc).isoformat(),
    method=summary['measurement_methods'],paired_count_check=summary['paired_count_check'],
    heldout_pair_check=summary['heldout_pair_check'],heldout_pair_rows=summary['heldout_pair_rows'],
    heldout_nonexact_count_predictions=summary['heldout_nonexact_count_predictions'],
    heldout_estimated_active_predictions=summary['heldout_estimated_active_predictions'],
    paired_count_mismatches=summary['paired_count_mismatches'],physical_csv_rows=summary['physical_csv_rows'],
    cache_loads=loads,new_fits=0,predictions_identical_to_completed_results=len(actual),
    previous_cache_files_unchanged=len(before),python=sys.version,
    new_native_measurements=False,new_canonical_calibration=False,price_publication=False)
(fixture/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('invocation','cache_loads')},indent=2),flush=True)
