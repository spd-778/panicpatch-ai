# Runbook: Downstream dependency timeout

Root cause class: `dependency_timeout`

## Symptoms and signals
Dependency latency and timeout count spike, p95/p99 latency very high, dependency error log signature present, own CPU often normal.

## Investigation checks
Identify which dependency, check its status and latency by endpoint, look for retry storms, verify timeouts and circuit breaker settings.

## Recommended actions (human decision)
Human decision: enable circuit breaker or fallback, shed non-critical traffic, contact dependency owner. Avoid increasing retries during an outage.

## Evidence to collect
Dashboard snapshot, log signature counts, deploy and config timeline, affected version and region, and what changed before the incident started.
