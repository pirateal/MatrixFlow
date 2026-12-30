# OpenCode single-agent 3D build experiment

**Branch:** `matrixflow-eight-agent-swarm-v1`  
**Latest agent run:** [52785609561](https://github.com/pirateal/MatrixFlow/actions/runs/52785609561)  
**Artifact:** [Agent run artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52785609561/artifacts/18256786038)

## Environment and model selection

- GitHub-hosted Ubuntu 24.04 x86-64, CPU-only.
- OpenCode v2.7.0 installed using its official installer.
- Ollama aliases exposed in OpenCode: `ollama/matrixflow-ling:latest`, `ollama/matrixflow-lfm:latest`, and `ollama/matrixflow-qwen:latest`.
- Ling 8B was selected for the build task.
- Ollama was forced to its CPU AVX2 backend after automatic backend selection crashed with a GGML backend assertion.
- The model was created with a 16,384-token context. Direct inference passed and `ollama ps` showed 100% CPU and context 16384.

The three model aliases were discoverable by OpenCode. Only Ling was used for the 3D task; LFM and Qwen were made selectable but not yet qualified in this run.

## What the agent actually did

The OpenCode agent successfully used its shell, read, and write tools. It:
- inspected the Vite project scaffold;
- wrote a Three.js reactor scene with rotating geometry, torus rings, point lights, a floor grid, particles, animation, and OrbitControls;
- wrote a Vite configuration and README;
- generated a production `dist/` bundle.

## Result and limitation

The workflow did **not** complete as a clean pass. The OpenCode session eventually returned `empty-response` after two continuations, and the bounded eight-minute command timeout ended the agent step. The requested agent report was not written, and the workflow's own HTTP verification step was not reached.

The first generated source also needed a repair: its OrbitControls import was incorrect, the HTML lacked the FPS HUD element, and the shadow receiver was not at the floor height. These were corrected in the downloadable build artifact.

## Independent repair verification

After repair, the project passed:
- Vite production build using the installed Vite CLI.
- HTTP 200 for `/`.
- HTTP 200 for `/src/main.js`.
- HTTP 200 for `/src/style.css`.

These checks verify build and HTTP delivery. A full interactive browser/WebGL visual test was not completed. The artifact includes the repaired source, build output, and `BUILD_VERIFICATION.md`.

## Conclusion

This proves that a single OpenCode process can connect to the local CPU Ollama model, discover the selectable model aliases, use terminal and file tools, and produce a substantial Three.js project. It does **not** yet prove reliable end-to-end autonomous completion: the agent did not finish its final report/verification cycle without intervention. The next qualification step is to reduce continuation overhead and test a short terminal task followed by a narrowly scoped source-edit/build task.

No changes were made to `main`.
