# GPU Physics Engine

A real-time 2D physics engine written in C++ and CUDA. The design goal is for simulation to run primarily on the GPU, with the CPU serving as a coordinator. All testing has been carried out on a GTX 1060 3GB NVIDIA card.

Three fluid solvers are implemented:
- Moving Least Squares Material Point Method (MPM): A weakly compressible solver that tracks each particle's position, compression, velocity and local velocity gradient, combining them on a background grid to model flow and pressure. The implementation is simple, operating on a single monolithic grid that spans the scene, and served as a pilot for subsequent development.
- Position-Based Fluids (PBF): A radius-based model that resists compression by iteratively solving density constraints for each particle against its neighbours within a local disc. It includes XSPH viscosity as well as artificial pressure to reduce clumping. The scene is split into fixed-capacity chunks, with the majority of work taking place in shared memory. Handles roughly 120k particles at a tick rate of ~30Hz.
- Implicit Pressure MPM (impMPM): A version of the material point method that uses red-black Gauss-Seidel sweeps to solve pressure before subtracting the result from the velocity field to correct its divergence. This enables the solver to model incompressibility at significantly larger timesteps, allowing for up to 0.7-2 million live particles at ~30Hz (depending on substep count) with more robust fluid behaviour under stress than either preceding solver. Operates on chunked scene data in a similar fashion to PBF.

## Layout

```
├───.vscode
├───libs
│   ├───common <-- Shared types, constants, macros, threading utilities
│   │   └───include
│   │       └───common
│   ├───cuda-engine <-- Fluid solvers
│   │   ├───include
│   │   │   └───cuda-engine
│   │   └───source
│   └───render <-- GUI/rendering resources and procedures
│       ├───include
│       │   └───render
│       └───source
└───main <-- Application entry points
```

## Starting points

- `main/MPM-master.cpp` — MLS-MPM driver
- `main/PBF-master.cpp` — PBF driver
- `main/impMPM-master.cpp` — implicit MPM driver
- `libs/cuda-engine/source/PBF.cu`/`MPM.cu`/`impMPM/impMPM.cu` — solver implementations
- `libs/cuda-engine/include/cuda-engine/cuda-engine.h` — the engine's public interface

## Building

Requires the CUDA Toolkit and the Windows SDK (Win32 and Direct3D 12). Only runs on Windows systems with NVIDIA hardware (sm_61+).

Configured with Ninja Multi-Config:

```
cmake -B build -G "Ninja Multi-Config"
cmake --build build --config Release --target PBF-master MPM-master impMPM-master
```

**Demo video/GIF coming soon**
