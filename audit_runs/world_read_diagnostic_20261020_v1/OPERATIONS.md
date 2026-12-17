Submission succeeded once, job pt-5586mrfi. Do not submit again.

The sealed submit.py expected JSON from create, but the CLI returned non-JSON with exit 0. The ID was recovered via jobs list --display-name fastwam-world-read-diagnostic-v1 -o json, then describe verified all requested resources/mounts. submission.json now prevents accidental re-submission. No experiment code changed after sealing.

Use describe total_replicas to verify requested worker count: resource_spec.replicas can be 0 while Pending.

Use --profile loop on every SCO call. Worker attempts and logs use UUIDs. There is no detached monitor or automatic retry.
