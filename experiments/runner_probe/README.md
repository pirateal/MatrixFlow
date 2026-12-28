# MatrixFlow GitHub Runner Hardware Probe

A read-only, short-duration inventory. It records the actual assigned OS image, CPU model and architecture, visible core counts, memory, cache details where exposed, storage, display/GPU devices, virtualization hints, network interfaces and native build tools.

The matrix probes seven standard GitHub-hosted labels: Ubuntu x64, Ubuntu ARM64, Ubuntu x64 slim, Windows x64, Windows ARM64, macOS ARM64 and macOS Intel x64.

A runner is counted as **verified available** only if its job starts and uploads an inventory artifact. A queued or unavailable label is not proof of availability. Guest-visible devices do not prove dedicated physical hardware, bare-metal access, RDMA or GPU capability unless the device is actually enumerated.

No compiler, SDK or package is installed. The probe runs only built-in OS inventory commands and Python.
