#!/usr/bin/env bash
# Uji beban LK-10: kirim N request POST /invocations ke load balancer dengan C request paralel.
N=${1:-300}; C=${2:-20}; URL=${3:-http://localhost:8090/invocations}
start=$(date +%s.%N)
seq 1 "$N" | xargs -P "$C" -I{} curl -s -o /dev/null -D - -X POST "$URL" \
  -H "Content-Type: application/json" -d @docker/mlflow_request.json \
  | tr -d '\r' | awk '/^HTTP/{code[$2]++} /^X-Served-By/{rep[$2]++} END{for(c in code) printf "HTTP %s: %d\n", c, code[c]; for(r in rep) printf "  %s: %d request\n", r, rep[r]}' | sort
end=$(date +%s.%N)
awk -v s="$start" -v e="$end" -v n="$N" 'BEGIN{printf "Durasi %.2f s, throughput %.1f req/s\n", e-s, n/(e-s)}'
