# Runbook: Traffic spike overload

Root cause class: `traffic_spike`

## Symptoms and signals
Traffic change is sharply positive, CPU and queue depth high, latency rises, errors moderate. Often marketing, bots, or a retry storm from clients.

## Investigation checks
Confirm traffic source and geography, check rate limits, autoscaling state, cache hit rate, and whether one client dominates.

## Recommended actions (human decision)
Human decision: scale out, enable rate limiting or queue shedding, serve cached or degraded responses. Watch database pool as the next bottleneck.

## Evidence to collect
Dashboard snapshot, log signature counts, deploy and config timeline, affected version and region, and what changed before the incident started.
