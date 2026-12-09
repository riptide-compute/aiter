#!/bin/bash
# matrix_fix.sh: runs inside the FFM container (cwd /work with orig/ new/ fwd_check).
# every kernel x {orig,new} x s_opt 0..7; batch kernels S=256 H=2, varlen kernels two sequences 256 + 160, H=2.
export SINK=-1e30 HSA_MODEL_LIB=/libhsakmtmodel.so HSA_MODEL_TOPOLOGY=/topology/mi450 ROCPROFILER_REGISTER_ENABLED=0 HSA_MODEL_TOML=/ffm_config.toml HSA_MODEL_ARGS=ffm_force_mem_dep_check
cd /work; ulimit -c 0
one() { # kind name mode opt
  kind=$1; n=$2; mode=$3; o=$4;
  case $n in *hd64*) dq=64; dv=64; sym=$(printf '_ZN5aiter%d%sE' ${#n} $n);; *hd128*) dq=128; dv=128;; *hd192x128*) dq=192; dv=128;; esac
  case $n in *hd192x128*) dq=192; dv=128;; esac
  sym=$(printf '_ZN5aiter%d%sE' ${#n} $n)
  case $n in *_mask*) c=1;; *) c=0;; esac
  if [ $kind = batch ]; then ex="2 256"; else ex="2 256 160"; fi
  tmp=$(mktemp); timeout 1500 ./fwd_check $kind $mode/$n.co $sym $dq $dv $o $c $ex > $tmp 2>&1; rc=$?
  r="rc=$rc $(grep -a -o -E 'invalid type [0-9]+|err=[^ ]+ bad=[0-9]+ nan=[0-9]+ hash=[0-9a-f]+' $tmp | tr '\n' ' ')"; rm -f $tmp
  echo "$kind $n $mode opt=$o causal=$c: $r"
}
export -f one
for f in orig/*.co; do n=$(basename $f .co); case $n in *varlen*) k=varlen;; *) k=batch;; esac
  for m in orig new; do for o in 0 1 2 3 4 5 6 7; do echo "$k $n $m $o"; done; done; done |
  xargs -P 24 -L1 bash -c 'one $0 $1 $2 $3'
