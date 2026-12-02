# Release Process

This is the checklist every service release follows. It is a fictional example document,
written for the Document Librarian demo corpus.

## Before the release

Cut a release branch from main and freeze it: only fixes for blocking bugs land after the cut.
Run the full test suite and the database migration dry-run against a copy of production data.
Write the changelog entry and tag the release candidate.

## Deploying

Deploy to staging first and let it soak for at least one hour under synthetic traffic.
Promote to production with a canary: five percent of traffic for thirty minutes, then the rest.
Watch the error-rate and latency dashboards during the canary window.

## Rolling back

If the canary's error rate rises above one percent, or p95 latency doubles, roll back at once.
Rolling back means redeploying the previous tagged image; never hot-patch production.
Database migrations must be backward compatible for one release so that a rollback never needs
a down-migration. After a rollback, open an incident and write a short post-mortem.
