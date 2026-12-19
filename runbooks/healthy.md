# Runbook: Healthy service baseline

Root cause class: `healthy`

## Symptoms and signals
Error rate under 1%, p95 latency near baseline, no log signature spikes.

## Investigation checks
Confirm dashboards are fresh and traffic is normal. Check recent deploys and dependency health before declaring healthy.

## Recommended actions (human decision)
No action. Keep monitoring error budget burn rate.

## Evidence to collect
Dashboard snapshot, log signature counts, deploy and config timeline, affected version and region, and what changed before the incident started.
