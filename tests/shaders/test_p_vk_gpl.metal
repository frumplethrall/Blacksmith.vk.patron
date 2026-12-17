#include <metal_stdlib>
using namespace metal;

[[visible]] float4 fn_gold() {
    return float4(1.0f, 0.75f, 0.0f, 1.0f);
}

[[visible]] float4 fn_teal() {
    return float4(0.0f, 0.8f, 0.75f, 1.0f);
}

struct VOut {
    float4 pos [[position]];
};

vertex VOut gpl_vs(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    VOut o;
    o.pos = float4(p[vid], 0.0f, 1.0f);
    return o;
}

fragment float4 gpl_fs(visible_function_table<float4()> tbl [[buffer(0)]],
                       constant uint &idx [[buffer(29)]]) {
    return tbl[idx]();
}
