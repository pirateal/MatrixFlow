# Daisy Local Observation Recording and Replay

The local capture preview can record a sequence of monitor frames without starting OBS, a MatrixFlow server, or a WebSocket session.

## Record a session

1. Run `run_capture_preview.bat`.
2. Select the physical display containing DayZ.
3. Tick **Record frames locally**.
4. Start preview.
5. Stop when finished.

The archive is created under:

```text
Documents\MatrixFlowSessions\capture_YYYYMMDD_HHMMSS\
  manifest.jsonl
  frames\
    frame_00000001_<sha256-prefix>.jpg
    frame_00000002_<sha256-prefix>.jpg
    ...
```

Recording is opt-in and remains local. The default archive limit is 2 GiB. If the limit is reached, recording stops with a visible capture error; no old frames are silently deleted. Screen recordings can contain private desktop information, so only record the dedicated game display and keep the archive private.

Each manifest record includes a schema version, sequence, timestamp, source, dimensions, byte count, frame SHA-256 and capture-health diagnostics.

## Replay

Run `run_replay.bat` and choose the archive folder, or pass it as a command-line argument:

```bat
run_replay.bat "%USERPROFILE%\Documents\MatrixFlowSessions\capture_YYYYMMDD_HHMMSS"
```

Replay verifies each frame's SHA-256 before displaying it. The slider supports frame-by-frame inspection; Play advances through recorded frames at the selected speed.

## Integrity and privacy

- Frame files are written via a temporary file and atomic rename.
- The manifest is append-only and flushed to disk.
- SHA-256 detects altered or damaged images.
- Archive paths are checked to prevent path traversal.
- There is no upload or network code in the recorder or replay utility.
- No screen recording is enabled unless the operator checks the recording box.
