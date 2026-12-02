# Data Retention Policy

A fictional retention policy written for the Document Librarian demo corpus.

## Retention periods

Application logs are kept for thirty days. Audit logs are kept for one year. Customer documents
are kept for as long as the account is active, and deleted ninety days after the account closes.
Backups are encrypted and expire after thirty-five days.

## Deletion requests

A customer can ask for their personal data to be erased. The request is acknowledged within two
working days and completed within thirty days. Deletion covers the primary database, the search
index and the vector store; backups age out on their normal schedule rather than being edited.

## Exceptions

Data under a legal hold is not deleted until the hold is lifted, even after a deletion request.
