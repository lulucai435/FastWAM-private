# OR scheduling monitor

Authorized pair: pt-msd9pe8b (01e) and pt-jitgzu6u (01e-02), profile loop,
workspace share-space-01e. No new jobs are created by this monitor.

A detached process checks both jobs every 15 seconds (plus API request time),
for up to seven days. STARTING by itself does not win: the installed CLI worker
table must show a host assignment in Pending/Running, or the job must have
already succeeded. When both are assigned, prefer the earlier platform start
time, falling back to first observation then fixed pair order.

Recheck before choosing and persist the decision before stopping the loser.
Never switch the loser after a stop request; this avoids cancelling both jobs.
Verify the loser reaches a terminal state and record DONE.json. Query errors
cause another check and do not trigger cancellation. This is polling, not an
atomic scheduler constraint; brief concurrent allocation is possible.

Monitor scope is fixed in watch.py to these exact IDs, expected commands, pools,
workspace and owner. It only invokes describe/get-workers/stop. A file lock
prevents duplicate monitors. It does not retry or relaunch GPU tasks.

Logs: events.jsonl and watch.log. Current observation: status.json.
Decision: decision.json. Confirmed completion: DONE.json. Seven-day expiry:
EXPIRED.json. Process metadata: process.json and launch.json. The process runs
in the escalated execution environment; its PID is not visible in the default
sandbox PID namespace. It survives this conversation turn, but depends on that
execution environment remaining alive. Six local decision/parser tests passed.

pt-msd9pe8b uses the historical worker.sh a1 command. The old failed a1 attempt
and worker log were moved with content-hash verification to
../failure_review/archived_a1_20261019/ before this monitor started. No other
active task used that directory. This leaves a fresh a1 path for that job while
pt-jitgzu6u uses a distinct UUID path. ARCHIVE.json records the exact relocation;
original sealed experiment files remain unchanged.
