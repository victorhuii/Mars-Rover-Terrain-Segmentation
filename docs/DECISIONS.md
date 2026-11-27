# Design choices

MarsTerrain — implementation rationale and tradeoffs.

| Choice | Why it fits this project | Cost or boundary |
| --- | --- | --- |
| Identity-aware grouped preparation | Reduce exact/linked image overlap and account for ignored or invalid pixels. | Conservative grouping still does not prove complete scene independence. |
| Small frozen ONNX model in the browser | Support local uploads without a hosted inference backend. | WASM/device speed and image preprocessing need parity checks. |
| Class-level metrics and source notices | Expose fragile rare-rock support alongside aggregate scores. | Segmentation is a research demo, not rover navigation or safety certification. |

## Evidence and scope

Documented identity audit, expert-label evaluation and ONNX/browser parity. Research model; imagery credited to NASA/JPL-Caltech and AI4Mars.

Ownership: **Original implementation**. Attribution and source notices remain in the [README](../README.md).

See [architecture](architecture.md) and [portfolio notes](portfolio.md) for implementation details and existing evidence. This documentation update does not add a new benchmark or training run.
