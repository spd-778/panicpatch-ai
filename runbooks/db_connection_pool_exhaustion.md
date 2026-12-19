# Runbook: Database connection pool exhaustion

Root cause class: `db_connection_pool_exhaustion`

## Symptoms and signals
DB pool used near 100%, many threads waiting for a connection, log signature db timeout, latency and HTTP 500 rising together.

## Investigation checks
Check pool active/idle/waiting counts, slow queries holding connections, connection leaks after deploy, and database CPU. Compare pool size with instance count.

## Recommended actions (human decision)
Human decision: raise pool size temporarily only if database has headroom, kill runaway queries with DBA approval, roll back leaking deploy. Never restart blindly.

## Evidence to collect
Dashboard snapshot, log signature counts, deploy and config timeline, affected version and region, and what changed before the incident started.
