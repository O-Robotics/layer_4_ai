# layer_4_ai

This source tree is reserved for AI- and model-driven runtime packages that do
not fit cleanly into navigation, controls, or hardware ownership.

## Goals

- Keep heavyweight inference dependencies separate from `layer_3_navigation`.
- Make AI bringup optional on robots that do not need perception.
- Provide a stable integration boundary so navigation consumes AI outputs rather
  than owning model runtimes directly.

## Current Packages

- `_amr_sweeper_layer_4_ai_bringup`
  - Optional layer-4 entrypoint that can launch AMR AI workloads.
- `amr_sweeper_object_detection`
  - Wrapper around upstream `yolo_ros` with AMR-oriented topic naming,
    filtering, and bringup defaults.

## Planned Additions

- `amr_sweeper_perception_msgs`
  - Shared AMR-specific perception message contracts when the generic upstream
    messages become too limiting.
- `amr_sweeper_dataset_tools`
  - Capture, export, and labeling helpers for AMR-specific training data.

## Dependency Boundary

This repo does not vendor `yolo_ros`. Instead, it keeps external model runtime
dependencies in a separate dependency manifest under `dependencies/`. That keeps
licensing, update cadence, and CUDA/TensorRT concerns isolated from the AMR core
navigation stack.
