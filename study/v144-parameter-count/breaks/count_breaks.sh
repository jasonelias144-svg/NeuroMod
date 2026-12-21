#!/usr/bin/env bash
# Break each check in count_v144_parameters.py on purpose, in a copied tree, and
# record which checks fail. Every run but the first should exit nonzero.
#
# Usage (from anywhere): bash count_breaks.sh WORKDIR [CACHEDIR]
# WORKDIR gets the copied tree and detail.txt. CACHEDIR (optional) keeps the
# release's ranges between runs; the --hash runs stream about 1.7 GB each.
#
# CC0-1.0. Written by Claude (AI), technical lead, 2026-12-21.
set -u
R=$(cd "$(dirname "$0")/../../.." && pwd); T=$1; C=${2:-}
mkdir -p "$T"; : > "$T/detail.txt"
M=reference/python/judan/r00/hf_release_judan_414720579/judan_414720579_manifest.json
DB=packages/v144-original/neuromod_v144_full_milestone.db
fresh() {
  rm -rf "$T/tree"; mkdir -p "$T/tree"
  for f in study/v144-parameter-count/count_v144_parameters.py study/v144-original/artifacts.json \
           study/v144-original/v144_parts_manifest.json $DB $M reference/python/v144.0.0/hf_release_v144/config.json \
           reference/python/judan/r00/experiments/judan_developmental/developmental_ledger.json; do
    mkdir -p "$T/tree/$(dirname "$f")"; cp "$R/$f" "$T/tree/$f"
  done
}
run() {
  name=$1; shift; rm -f "$T/out.json"
  cache=(); [ -n "$C" ] && cache=(--cache "$C")
  python3 -I "$T/tree/study/v144-parameter-count/count_v144_parameters.py" "$T/out.json" "$@" "${cache[@]}" > "$T/log.txt" 2>&1; e=$?
  if [ -f "$T/out.json" ]; then
    f=$(python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));print([k for k,v in d['checks'].items() if not v])" "$T/out.json")
  else f="no output: $(tail -1 "$T/log.txt")"; fi
  echo "$name | exit=$e | failed: $f" | tee -a "$T/detail.txt"
}
edit_json() { python3 -I -c "import json,sys;p=sys.argv[1];d=json.load(open(p));exec(sys.argv[2]);json.dump(d,open(p,'w'))" "$T/tree/$1" "$2"; }
edit_db() { python3 -I -c "import sqlite3,sys;c=sqlite3.connect(sys.argv[1]);c.execute(sys.argv[2]);c.commit()" "$T/tree/$DB" "$1"; }
ZEROS=$(printf '0%.0s' $(seq 64))

fresh; run "unchanged copy (--hash --experts)" --hash --experts
fresh; edit_json $M "d['combined_trained_parameters']+=1"; run "the manifest's total +1"
fresh; edit_json $M "d['breakdown']['sparse_moe_12L_95E_total']+=1"; run "its transformer figure +1"
fresh; edit_json $M "d['breakdown']['coder_mlp_H14784']+=1"; run "its coder figure +1"
fresh; edit_json $M "d['breakdown']['adapters_86_total']-=1"; run "its adapter figure -1"
fresh; edit_json $M "d['breakdown']['sparse_moe_12L_95E_active']+=1"; run "its active-per-token figure +1 (--experts)" --experts
fresh; edit_db "update neural_adapter_weights set sha256='$ZEROS' where rowid=(select min(rowid) from neural_adapter_weights where kind='adapter_npz')"; run "one adapter's recorded hash zeroed"
fresh; edit_db "update neural_adapter_weights set param_count=param_count+1 where filename='lora_python_algo_v45.npz'"; run "one left-out adapter's recorded size +1"
fresh; edit_json study/v144-original/v144_parts_manifest.json "d['binaries'][0]['chunks'][2]['size']+=1"; run "one piece's recorded size +1"
fresh; edit_json reference/python/v144.0.0/hf_release_v144/config.json "d['transformer']['top_k']=3"; run "the configured top-k set to 3 (--experts)" --experts
fresh; sed -i 's#"active_expert_slots": "53/1140"#"active_expert_slots": "54/1140"#' "$T/tree/reference/python/judan/r00/experiments/judan_developmental/developmental_ledger.json"; run "the ledger's slots in use set to 54/1140 (--experts)" --experts
fresh; sed -i "s/85a5f517051b284e444d72785d6fbaa4f0037a50a2c4db4b5355e764cd280db9/$ZEROS/" "$T/tree/study/v144-parameter-count/count_v144_parameters.py"; run "the transformer's recorded SHA-256 zeroed (--hash)" --hash
fresh; sed -i "s/680a6bd7437439313feb30a29a9c93e302d60cd188c5e47c04b0cc8700767733/$ZEROS/" "$T/tree/study/v144-parameter-count/count_v144_parameters.py"; run "the coder's recorded SHA-256 zeroed (--hash)" --hash
rm -rf "$T/tree" "$T/out.json" "$T/log.txt"
