#!/usr/bin/env bash
set -euo pipefail
set +x
source /data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh
: "${BRAINPP_ACCESS_KEY:?personal BRAINPP_ACCESS_KEY is not set}"
: "${BRAINPP_SECRET_KEY:?personal BRAINPP_SECRET_KEY is not set}"
export STEPMIND_BACKEND=rjob
export TMPDIR=/data/ycfeng/tmp
export PYTHONPATH="/data/ycfeng/steptron${PYTHONPATH:+:$PYTHONPATH}"
exec bash /data/ycfeng/tmp/d31_prefill_source_followup_20261031_01/stages/h20032_prefill_kernel_only_source_followup_20261031_01/stage/submit.sh
