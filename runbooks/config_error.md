# Runbook: Configuration error

Root cause class: `config_error`

## Symptoms and signals
Config error log signature spikes, errors start after a config change or deploy, stack traces mention missing or invalid settings.

## Investigation checks
Diff the config change, validate schema and secrets presence without printing secret values, check environment differences between staging and production.

## Recommended actions (human decision)
Human decision: revert the config change, fix validation so bad config fails at startup in staging, add a config-change alert.

## Evidence to collect
Dashboard snapshot, log signature counts, deploy and config timeline, affected version and region, and what changed before the incident started.
