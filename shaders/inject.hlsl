#include "fluid_common.hlsli"

static const float  EMITTER_RADIUS        = 0.06;
static const float  EMIT_DENSITY_RATE     = 2.0;
static const float  EMIT_TEMPERATURE_RATE = 4.0;
static const float  DENSITY_MAX     = 1.0;
static const float  TEMPERATURE_MAX = 4.0;

[numthreads(8, 8, 8)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id >= pc.gridResolution)) return;
    if (pc.emitterActive == 0) return;   // no injection at all unless the mouse is held over the box

    float3 normPos = (float3(id) + 0.5) / float(pc.gridResolution);
    float  dist    = length(normPos - pc.emitterPos);
    float  falloff = saturate(1.0 - dist / EMITTER_RADIUS);
    if (falloff <= 0.0) return;

    float d = densityRead[id];
    float t = temperatureRead[id];
    d = min(d + falloff * EMIT_DENSITY_RATE * pc.dt, DENSITY_MAX);
    t = min(t + falloff * EMIT_TEMPERATURE_RATE * pc.dt, TEMPERATURE_MAX);
    densityRead[id]     = d;
    temperatureRead[id] = t;
}