# Runbook: Memory leak and OOM kills

Root cause class: `memory_leak_oom`

## Symptoms and signals
Memory climbs toward 100%, GC pauses grow, OOM log signature appears, restarts increase, latency rises before each restart.

## Investigation checks
Graph memory over hours, check heap dumps and recent changes to caching or queues, verify container memory limits and restart reasons.

## Recommended actions (human decision)
Human decision: rolling restart to restore service, raise memory limit only as a temporary measure, file a leak investigation with heap evidence.

## Evidence to collect
Dashboard snapshot, log signature counts, deploy and config timeline, affected version and region, and what changed before the incident started.
