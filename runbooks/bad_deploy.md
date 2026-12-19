# Runbook: Bad deploy regression

Root cause class: `bad_deploy`

## Symptoms and signals
Errors and stack traces spike minutes after a deploy. minutes_since_deploy is small and the new version correlates with HTTP 500s.

## Investigation checks
Compare error rate by version, read the diff and feature flags, check canary metrics, verify migrations and config shipped with the release.

## Recommended actions (human decision)
Human decision: roll back or halt rollout, disable the feature flag, then reproduce in staging. Record the bad version in the incident timeline.

## Evidence to collect
Dashboard snapshot, log signature counts, deploy and config timeline, affected version and region, and what changed before the incident started.
