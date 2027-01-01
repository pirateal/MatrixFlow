# Pilot test coverage

The test suite uses mocked HTTP responses only. It verifies registration challenge
handling, restrictive credential-file permissions, refusal to overwrite an existing
identity key, invalid-key rejection, and idempotent offer publication.

It does not contact Claw Exchange, create an identity, publish an offering, join a
project, or execute third-party workloads. Those are separate operator-authorized
steps after this safety and compatibility test passes.
