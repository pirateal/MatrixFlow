# MatrixFlow Petals Live Dashboard

This lab runs four independent GitHub-hosted CPU workers and a fifth gateway runner.

## What is distributed

- Model: `bigscience/bloom-1b1`
- Petals/Hivemind DHT discovery and relay transport
- Four non-overlapping transformer block partitions: 0–5, 6–11, 12–17, 18–23
- One gateway runner hosts the browser dashboard and streams generation requests across all four workers.
- The dashboard reports model readiness, block coverage, peer identity, assigned layers, measured gateway RTT, generation speed, and gateway host memory/CPU.

## Browser interface

The dashboard provides a live worker map, streamed chat, resettable conversation, browser speech-to-text, and browser text-to-speech. The speech features use the browser Web Speech APIs; they are not native audio inference in SmolLM.

Image, video, and audio understanding are not claimed by this Petals text model. A separate native multimodal model evaluation is required for those features.

## Access and lifetime

The workflow creates a temporary Cloudflare quick tunnel and a random bearer key. The tunnel URL is written to the Actions run summary; the key is uploaded as a short-lived `petals-dashboard-access` artifact. The browser UI asks for that key. The access artifact expires after one day, and the gateway/worker jobs stop after the interactive session.

This is an experimental public-network tunnel. Do not enter private or sensitive data.


Dashboard workflow configuration refreshed for the BLOOM-1.1B four-worker interactive session.
