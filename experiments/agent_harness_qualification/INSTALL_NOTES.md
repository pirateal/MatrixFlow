# Capability suite execution note

The workflow uses a user-local npm prefix for Node-based harness CLIs so installation does not require writing symlinks under `/usr/local/bin`. This is required on standard GitHub-hosted runners.

The first harness smoke run exposed this setup defect: npm global installs attempted to create symlinks in `/usr/local/bin` and failed with EACCES before any model/harness interaction. That is a runner installation issue, not evidence that the model cannot use tools. The capability suite corrects this and retains install logs separately from agent-task evidence.
