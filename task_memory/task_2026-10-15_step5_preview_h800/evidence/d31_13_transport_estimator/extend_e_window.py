"""Add E t040 at its logged native capture width (24), with current interpolation.

The base price data have no b24 measurement. Keep the two admitted endpoints
and public-loader interpolation explicit; do not invent raw b24 samples.
"""
import argparse
import json
from pathlib import Path

from compare_transport import (ROOT, ORIGINAL, P1, INPUTS, identity, layer_dispatch_from,
                               read_native, prices, benchmark, splits)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',type=Path,required=True)
    parser.add_argument('--native-e',type=Path,required=True)
    args=parser.parse_args()
    x=json.loads(args.comparison.read_text())
    dispatches=layer_dispatch_from(ROOT/'data/config/models/stepfun-ai__Step-5-Preview.json')
    x['native']['e_t040']=read_native(args.native_e,2,dispatches,1000)
    assert set(x['native']['e_t040']['width_buckets'])=={'24'}
    endpoints={}
    for width in (16,32):
        endpoints[str(width)],backend=prices(2,width)
    current={}
    for key in endpoints['16']:
        if key=='tp_all_reduce':
            actual=backend.predict_allreduce(24*8192,8,comm_domain='ATTN_TP',cuda_graph=True)*1000
        else:
            op,rb={'fp8_dispatch':('all_gatherv',4288),'bf16_dispatch':('all_gatherv',8256),
                   'combine':('reduce_scatterv',8192)}[key]
            actual=backend.predict_dp_rows(op,(24,24),rb,True,'dp')*1000
        current[key]={'source':endpoints['16'][key]['source'], 'price_us':actual,'loader_price_us':actual,
                      'source_rows':[], 'row_medians':{'n':0},
                      'interpolation':{'statistic':'existing log-log measured-curve interpolation at 24 between 16 and 32 rows',
                                       'lower':endpoints['16'][key],'upper':endpoints['32'][key]}}
    x['prices']['dp2']['24']=current
    x['original']['dp2']['24']=benchmark(ORIGINAL/'d31_h200_s2_20261026_01/artifacts/collectives',2,24,backend)
    x['p1_controls']['dp2']['24']=benchmark(P1/'d31_13_p1_dp2_20261102a/collectives',2,24,backend)
    x['splits']['e_t040_b24']=splits(x['native']['e_t040']['width_buckets']['24'],
                                   x['p1_sequence']['dp2']['cases']['graph_decode_b24'],current)
    # Parse the actual emitted native capture grid rather than infer defaults.
    import ast,re
    path=Path('/data/ycfeng/tmp/step5_d31_devtl_20261026/h200_32_devtl01/stage/evidence/nodes/gpu-h200-1033.lgcm.sh.istep.fun/server.log')
    for line_number,line in enumerate(path.read_text().splitlines(),1):
        match=re.search(r"'cudagraph_capture_sizes': (\[[^\]]+\])",line)
        if match:
            x['native_capture_receipt']={'source':str(path),'line':line_number,'sizes':ast.literal_eval(match.group(1)),
                                        'dp2_recorded':'data_parallel_size=2' in line}
            identity(path);break
    assert x['native_capture_receipt']['dp2_recorded']
    # The load histogram includes widths above the traced/P1 comparison range.
    # Rebucket those counts using the actual emitted grid, including 40 and 56.
    from collections import Counter
    grid = x['native_capture_receipt']['sizes']
    histogram = Counter()
    for request, count in x['e_load_distribution']['rows']:
        histogram[next(w for w in grid if w >= request)] += count
    x['e_load_distribution']['counts_by_inferred_capture_width'] = dict(histogram)
    x['e_load_distribution']['capture_grid_source'] = x['native_capture_receipt']
    identity(Path(__file__))
    x['inputs'].update(INPUTS)
    args.comparison.write_text(json.dumps(x,indent=2)+'\n')
    print(json.dumps({'e_t040_groups':x['native']['e_t040']['matched_groups'],
                      'width':24,'splits':x['splits']['e_t040_b24']},indent=2))


if __name__=='__main__':
    main()
