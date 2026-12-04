#pragma once
#include "constants.h"
#include <stdint.h>
typedef uint32_t Bitmask;
typedef int32_t Fixed;
typedef int32_t CudaStreamPriority;

enum class RenderMode : int32_t
{
    RELEASE,
    RAW_PARTICLES,
    VEL_COLOURS
};

// Will eventually turn into proper user settings with a permanent home in secondary memory.
struct GUISettings
{
    // User settings
    uint32_t rect_width  = 0; // Resolution X dim of the user's monitor
    uint32_t rect_height = 0; // Resolution Y dim of the user's monitor
    int32_t FPS          = 60;
    bool vsync           = true;
    bool fullscreen      = false; // Borderless fullscreen (true) or windowed mode (false)

    // Dev settings (temporary)
    float render_scale = 0; // sim -> renderer coordinate scale factor
    RenderMode mode    = RenderMode::RAW_PARTICLES;
};

// Tells the renderer what part of the sim output to capture, where x and y describe the top left corner of
// the camera capture region in sim output space.
struct CameraSpan
{
    int32_t x   = 0;
    int32_t y   = 0;
    size_t w    = 0;
    size_t h    = 0;
    double zoom = 1.f; // Inverted - i.e. x2 zoom is expressed as 0.5, x4 as 0.25 etc
};
