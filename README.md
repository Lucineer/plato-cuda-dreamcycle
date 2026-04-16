# PLATO CUDA Dreamcycle — GPU Task Scheduling Room

Enqueue CUDA/PTX kernels with resource budgets, compile and validate against constraints.

## Actions
- `enqueue` — submit kernel with GPU budget (max_registers, min_occupancy, target)
- `compile` — compile and validate against budget constraints
- `queue` — view pending GPU task queue

## Budget System
Each task specifies:
- `max_registers`: max registers per thread (1-255)
- `min_occupancy`: minimum SM occupancy (0-100%)
- `target`: GPU architecture (sm_87, sm_89, etc.)

Tasks that compile but exceed budget are marked `budget_exceeded`.

## Fleet Integration
- **cuda-dream-cycle** (Rust): Production GPU task scheduler
- **JC1**: Validates on Jetson sm_87
- **Forgemaster**: Validates on RTX 4050 sm_89
