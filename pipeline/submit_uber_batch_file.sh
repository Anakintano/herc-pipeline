#!/bin/bash

mkdir -p logs/

while read line; do
  if [[ -z "${line}" ]]; then
    continue
  fi
  paths=(${line})
  pgs="$(echo ${paths[0]} | sed 's/%20/ /g')"
  spec="$(echo ${paths[1]} | sed 's/%20/ /g')"
  name="$(echo ${paths[2]} | sed 's/%20/ /g')"
  ./submit_uber_pipeline.sh "${PSCRATCH}/herculaneum/${pgs}" "${PSCRATCH}/herculaneum/${spec}" "${name}"
done < $1
