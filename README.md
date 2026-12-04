

https://github.com/user-attachments/assets/7da4894a-bdae-4d77-9cd7-5c61c5c54e0a

# GPU Physics Engine

A real-time 2D physics engine written in C++ and CUDA. The design goal is for simulation to run primarily on the GPU, with the CPU serving as a coordinator. All testing has been carried out on a GTX 1060 3GB NVIDIA card.

Three fluid solvers are implemented:
- Moving Least Squares Material Point Method (MPM): A weakly compressible solver that tracks each particle's position, compression, velocity and local velocity gradient, combining them on a background grid to model flow and pressure. The implementation is simple, operating on a single monolithic grid that spans the scene, and served as a pilot for subsequent development.
- Position-Based Fluids (PBF): A radius-based model that resists compression by iteratively solving density constraints for each particle against its neighbours within a local disc. It includes XSPH viscosity as well as artificial pressure to reduce clumping. The scene is split into fixed-capacity chunks, with the majority of work taking place in shared memory. Handles roughly 120k particles at a tick rate of ~30Hz.
- Implicit Pressure MPM (impMPM): A version of the material point method that uses red-black Gauss-Seidel sweeps to solve pressure before subtracting the result from the velocity field to correct its divergence. This enables the solver to model incompressibility at significantly larger timesteps, allowing for up to 0.7-2 million live particles at ~30Hz (depending on substep count) with more robust fluid behaviour under stress than either preceding solver. Operates on chunked scene data in a similar fashion to PBF.

## Demonstations and Comments
The following are videos showcasing the three solvers as fluid fills the scene. All three are simulated at 31.25Hz. The background grids in the PBF and impMPM demos delineate chunk boundaries.

### MPM
A single hosepipe emitter populating the scene with ~100,000 particles. Simulated at 31.25Hz with 30 substeps per tick (~11ms against a 32ms tick budget). The back


https://github.com/user-attachments/assets/63d18bc0-eb0e-460e-8503-0c53faae4b87


Note the incongruity between the volume of fluid emitted and the final of the resulting pool. This relaxation into over-density worsens with hydrostatic depth and is only remediated by reducing $dt$, meaning the quality of the simulation depends on a variable substep count that scales prohibitively for the purposes of real-time simulation.

### PBF
A single hosepipe emitter populating the scene with ~100,000 particles. Simulated at 31.5Hz with 20 substeps per tick and 2 density constraint iterations per substep (~24ms against a 32ms budget).


https://github.com/user-attachments/assets/bf42f663-f127-43d9-a91a-04cc3971442e


While PBF shows no apparent volume loss under gravity here, it can be overwhelmed. While invisible in this demo, particles near the bottom of the hydrostatic column never settle and vibrate as the pressure of the fluid above fights against the density correction solve, eventually leading to violent thrashing under sufficient stress. This tension between solver and body forces also gives the fluid a "bouncy" character that can only be moderated by increasing the number of per-substep solver iterations, which quickly becomes expensive. These limitations, along with the comparatively high base computational cost, motivated me to reconsider discarding MPM and led me to explore implicit pressure versions.

### Implicit Pressure MPM
Two intersecting hosepipe emitter streams populating the scene with ~300,000 particles. Simulated at 31.25Hz with 14 substeps per tick and 2 pressure solver iterations per substep (~7.5ms against a 32ms budget).


https://github.com/user-attachments/assets/17b3be29-1a4e-4da3-b66e-90301ef6ce6a


This video demonstrates the relative superiority of this solver over the previous two, where it suffers none of the volumetric relaxation of ordinary MPM and avoids the springiness of PBF while simulating three times the number of particles in less time per tick. The behaviour is robust, resisting any visible compression in hydrostatic columns up to ~4000 grid cells deep and maintaining physcial stability well beyond. For these reasons, I have retired the previous two solvers and shall continue development solely with this one.

## Layout

```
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
