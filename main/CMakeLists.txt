# ===== PBF =================================================
add_executable(PBF-master
    master.manifest
    PBF-master.cpp)

target_link_libraries(PBF-master PRIVATE 
    winmm.lib
    CUDA::cudart
    cuda-engine
    render
    engine::common)

target_compile_definitions(PBF-master PRIVATE
    UNICODE
    _UNICODE
    NOMINMAX 
    WIN32_LEAN_AND_MEAN)

# ===== Explicit MPM ========================================
add_executable(MPM-master
    MPM-master.cpp
    master.manifest)

target_link_libraries(MPM-master PRIVATE 
    winmm.lib
    CUDA::cudart
    cuda-engine
    render
    engine::common)

target_compile_definitions(MPM-master PRIVATE
    UNICODE
    _UNICODE
    NOMINMAX 
    WIN32_LEAN_AND_MEAN)

# ===== Implicit MPM ========================================
add_executable(impMPM-master
    impMPM-master.cpp
    master.manifest)

target_link_libraries(impMPM-master PRIVATE 
    winmm.lib
    CUDA::cudart
    cuda-engine
    render
    engine::common)

target_compile_definitions(impMPM-master PRIVATE
    UNICODE
    _UNICODE
    NOMINMAX 
    WIN32_LEAN_AND_MEAN)