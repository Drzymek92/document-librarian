# Incident Runbook

A fictional on-call runbook, part of the Document Librarian demo corpus.

## Severity levels

SEV1: customers cannot use the product at all, or data is at risk. Page the on-call engineer and
the incident commander immediately.
SEV2: a major feature is degraded for many users. Page the on-call engineer.
SEV3: a minor defect with a workaround. Open a ticket; no page.

## Database failover

When the primary database stops accepting writes, confirm the outage from two independent probes
before acting. Promote the replica with the least replication lag, then point the connection
pooler at it. Expect up to two minutes of write errors during the switch. Rebuild the old primary
as a new replica afterwards; never bring it back as primary without a full resync.

## Communication

Post an update in the status channel every thirty minutes during a SEV1, even if nothing changed.
Name one person as the single voice to customers.
