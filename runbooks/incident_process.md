# Runbook: General incident investigation process

Root cause class: `incident_process`

## Symptoms and signals
Start with user impact: error rate, latency, affected region and version. Separate observed facts from hypotheses. Note missing evidence explicitly.

## Investigation checks
Build a timeline, check recent deploys and config changes, compare with healthy baseline, then test one hypothesis at a time with a named owner.

## Recommended actions (human decision)
Human in the loop always: AI suggests checks, an engineer decides and acts. No autonomous remediation. Write a blameless postmortem after recovery.

## Evidence to collect
Dashboard snapshot, log signature counts, deploy and config timeline, affected version and region, and what changed before the incident started.
