# Runbook: Disk full

Root cause class: `disk_full`

## Symptoms and signals
Disk used near 100%, disk-full log signature, writes fail, stack traces rise, queues grow.

## Investigation checks
Find largest directories, log rotation state, core dumps, database WAL growth, and which process writes fastest.

## Recommended actions (human decision)
Human decision: rotate or compress logs, expand volume, move data with approval. Never delete database files to free space.

## Evidence to collect
Dashboard snapshot, log signature counts, deploy and config timeline, affected version and region, and what changed before the incident started.
