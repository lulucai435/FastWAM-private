#!/usr/bin/env bash
set -u

JOB_ID="pt-siv38eom"
WORKSPACE="share-space-01e"
SCO="/tmp/sco_home/.sco/bin/sco"
LOG="/data/code/FastWAM/audit_runs/first_step_scalar_20260914_v4/job_state.log"

while true; do
  NOW="$(date --iso-8601=seconds)"
  JSON="$(env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy HOME=/tmp/sco_home XDG_CONFIG_HOME=/tmp/sco_home/.config "${SCO}" --profile loop acp jobs describe "${JOB_ID}" --workspace-name "${WORKSPACE}" --format json 2>&1)"
  STATUS=$?
  if (( STATUS != 0 )); then
    printf '%s query_error=%s %s\n' "${NOW}" "${STATUS}" "${JSON}" >> "${LOG}"
    sleep 30
    continue
  fi
  STATE="$(printf '%s' "${JSON}" | jq -r '.state // "UNKNOWN"')"
  printf '%s state=%s\n' "${NOW}" "${STATE}" >> "${LOG}"
  case "${STATE}" in
    SUCCEEDED|FAILED|STOPPED|DELETED|CANCELED|CANCELLED)
      exit 0
      ;;
  esac
  sleep 30
done
