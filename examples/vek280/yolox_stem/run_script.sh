#!/usr/bin/env bash
set -euo pipefail

MODE=${1:-stem}
HEIGHT=${2:-8}
WIDTH=${3:-8}
ITERATIONS=${4:-1}
REPETITIONS=${5:-1}
DELAY=${6:-0}

if [ "${MODE}" != "stem" ] && [ "${MODE}" != "identity" ]; then
    echo "ERROR: mode must be 'stem' or 'identity', got '${MODE}'"
    exit 1
fi

if [ -z "${SERVER_IP_PORT:-}" ]; then
    export SERVER_IP_PORT=127.0.0.1:8080
fi

mkdir -p output
echo "INFO: Connecting to test harness server at ${SERVER_IP_PORT}"
set +e
./client_exe vek280_test_harness.xclbin "${MODE}" "${HEIGHT}" "${WIDTH}" "${ITERATIONS}" "${REPETITIONS}" "${DELAY}"
return_code=$?
set -e
if [ ${return_code} -ne 0 ]; then
    echo "ERROR: TEST FAILED, RC=${return_code}"
    exit ${return_code}
fi

echo "INFO: TEST PASSED, RC=0"
