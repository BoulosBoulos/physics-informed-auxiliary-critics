#!/bin/bash
# For each SUMO version, replay the rule-based reference on 1b/stem_left seeds 1042..1051 and print outcomes.
SV=/tmp/claude-0/-home-claude/dca90c0a-4362-5b9f-bde6-4c32e35cd89f/scratchpad/sv
for v in "$@"; do
  T=/tmp/claude-0/sumo_v$v
  if [ ! -d $T/sumo ]; then pip install -q --no-deps --target $T eclipse-sumo==$v traci==$v sumolib==$v > /dev/null 2>&1; fi
  ver=$(PATH=$T/sumo/bin:$PATH sumo --version 2>/dev/null | head -1)
  echo "=== $v :: $ver"
  PATH=$T/sumo/bin:$PATH SUMO_HOME=$T/sumo PYTHONPATH=$T timeout 900 python3 $SV/repro_rb.py /home/claude/repo 1b stem_left 1042 10 2>&1 | grep "^RES" | awk '{printf "%s:%s:%s ", $2,$3,$4} END {print ""}'
  (cd /home/claude/repo && git checkout -q scenarios/)
done
echo PROBE_DONE
