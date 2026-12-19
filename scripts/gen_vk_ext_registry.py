#!/usr/bin/env python3
"""
Blacksmith/scripts/gen_vk_ext_registry.py
Build-time Vulkan 1.4 extension registry generator from Khronos vk.xml.

Derives extension names, spec_versions, types (instance vs device), and
inter-extension dependency closures directly from Khronos vk.xml, then binds
each extension to Blacksmith's live runtime vk_ans_props_pkt_t feature bitmasks
(computed from live bs_core_caps_t in p_vk_device_query.c).

Emits pure-C23 const tables into build/gen/p_vk_ext_registry_gen.c (zero
mutable globals, zero hand-maintained string arrays in p_vk_device_query.c).
"""
from __future__ import annotations

import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

CORE_PROMO_VERSIONS: frozenset[str] = frozenset({
    "VK_VERSION_1_0",
    "VK_VERSION_1_1",
    "VK_VERSION_1_2",
    "VK_VERSION_1_3",
    "VK_VERSION_1_4",
})

# Core 1.1-1.4 promoted optional extensions whose semantics are legitimately
# NOT implemented on Apple Silicon / Metal 4 (audited by Gate A18).
UNSUPPORTED_PROMOTED_EXTS: dict[str, str] = {
    "VK_KHR_external_semaphore_capabilities": "no OS external-semaphore handle import/export",
    "VK_KHR_external_fence_capabilities":     "no OS external-fence handle import/export",
    "VK_KHR_external_semaphore":              "no OS external-semaphore handle import/export",
    "VK_KHR_external_fence":                  "no OS external-fence handle import/export",
    "VK_KHR_shader_atomic_int64":             "64-bit integer buffer atomics not yet lowered in Smelter",
    "VK_EXT_4444_formats":                    "A4R4G4B4/A4B4G4R4 formats not yet mapped in p_vk_abi_maps.c",
    "VK_EXT_ycbcr_2plane_444_formats":        "2-plane 444 YCbCr formats not implemented on Metal",
    "VK_EXT_pipeline_protected_access":       "DRM protected memory not available on macOS Metal",
}

# Feature gates for promoted Core 1.1-1.4 extensions: maps extension name ->
# dict of live runtime bitmask requirements evaluated in p_vk_device_query.c.
# Any promoted extension NOT listed here and NOT in UNSUPPORTED_PROMOTED_EXTS
# is unconditionally advertised as part of the Vulkan 1.4 core baseline.
PROMOTED_FEAT_GATES: dict[str, dict[str, str | int]] = {
    # Vulkan 1.1 promoted
    "VK_KHR_16bit_storage":                       {"v11": "VK_FEAT_V11_STORAGE_16"},
    "VK_KHR_multiview":                           {"v11": "VK_FEAT_V11_MULTIVIEW"},
    "VK_KHR_variable_pointers":                   {"v11": "VK_FEAT_V11_VAR_POINTERS"},
    "VK_KHR_sampler_ycbcr_conversion":            {"v11": "VK_FEAT_V11_YCBCR"},
    "VK_KHR_shader_draw_parameters":              {"v11": "VK_FEAT_V11_DRAW_PARAMS"},
    # Vulkan 1.2 promoted
    "VK_KHR_sampler_mirror_clamp_to_edge":        {"v12": "VK_FEAT_V12_MIRROR_CLAMP"},
    "VK_KHR_draw_indirect_count":                 {"v12": "VK_FEAT_V12_DRAW_IND_COUNT"},
    "VK_KHR_8bit_storage":                        {"v12": "VK_FEAT_V12_STORAGE_8"},
    "VK_KHR_shader_float16_int8":                 {"v12": "VK_FEAT_V12_FLOAT16_INT8"},
    "VK_EXT_descriptor_indexing":                 {"v12": "VK_FEAT_V12_DESC_INDEXING"},
    "VK_EXT_scalar_block_layout":                 {"v12": "VK_FEAT_V12_SCALAR_BLOCK_LAYOUT"},
    "VK_KHR_imageless_framebuffer":               {"v12": "VK_FEAT_V12_IMAGELESS_FB"},
    "VK_KHR_uniform_buffer_standard_layout":      {"v12": "VK_FEAT_V12_UBO_STD_LAYOUT"},
    "VK_KHR_shader_subgroup_extended_types":      {"v12": "VK_FEAT_V12_SUBGROUP_EXT_TYPES"},
    "VK_KHR_separate_depth_stencil_layouts":      {"v12": "VK_FEAT_V12_SEP_DS_LAYOUTS"},
    "VK_EXT_host_query_reset":                    {"v12": "VK_FEAT_V12_HOST_QUERY_RESET"},
    "VK_KHR_timeline_semaphore":                  {"v12": "VK_FEAT_V12_TIMELINE_SEMAPHORE"},
    "VK_KHR_buffer_device_address":               {"v12": "VK_FEAT_V12_BUFFER_DEVICE_ADDR"},
    "VK_KHR_vulkan_memory_model":                 {"v12": "VK_FEAT_V12_VULKAN_MEM_MODEL"},
    "VK_EXT_shader_viewport_index_layer":         {"v12": "VK_FEAT_V12_SHADER_OUT_VP_LAYER"},
    "VK_EXT_sampler_filter_minmax":               {"v12": "VK_FEAT_V12_SAMPLER_MINMAX"},
    # Vulkan 1.3 promoted
    "VK_EXT_image_robustness":                    {"v13": "VK_FEAT_V13_ROBUST_IMAGE_ACCESS"},
    "VK_EXT_inline_uniform_block":                {"v13": "VK_FEAT_V13_INLINE_UNIFORM_BLOCK"},
    "VK_EXT_pipeline_creation_cache_control":     {"v13": "VK_FEAT_V13_PIPE_CACHE_CONTROL"},
    "VK_EXT_private_data":                        {"v13": "VK_FEAT_V13_PRIVATE_DATA"},
    "VK_EXT_shader_demote_to_helper_invocation":  {"v13": "VK_FEAT_V13_DEMOTE_HELPER"},
    "VK_KHR_shader_terminate_invocation":         {"v13": "VK_FEAT_V13_TERMINATE_INVOCATION"},
    "VK_EXT_subgroup_size_control":               {"v13": "VK_FEAT_V13_SUBGROUP_SIZE_CTRL"},
    "VK_KHR_synchronization2":                    {"v13": "VK_FEAT_V13_SYNC2"},
    "VK_KHR_zero_initialize_workgroup_memory":    {"v13": "VK_FEAT_V13_ZERO_INIT_WG_MEM"},
    "VK_KHR_dynamic_rendering":                   {"v13": "VK_FEAT_V13_DYNAMIC_RENDERING"},
    "VK_KHR_shader_integer_dot_product":          {"v13": "VK_FEAT_V13_INT_DOT_PRODUCT"},
    "VK_KHR_maintenance4":                        {"v13": "VK_FEAT_V13_MAINTENANCE4"},
    "VK_EXT_extended_dynamic_state":              {"v13": "VK_FEAT_V13_EXT_DYN_STATE"},
    "VK_EXT_extended_dynamic_state2":             {"v13": "VK_FEAT_V13_EXT_DYN_STATE_2"},
    "VK_EXT_texel_buffer_alignment":              {"v13": "VK_FEAT_V13_TEXEL_BUF_ALIGN"},
    "VK_EXT_texture_compression_astc_hdr":        {"v13": "VK_FEAT_V13_TEX_COMP_ASTC_HDR"},
    # Vulkan 1.4 promoted
    "VK_KHR_global_priority":                     {"v14": "VK_FEAT_V14_GLOBAL_PRIO_QUERY"},
    "VK_EXT_pipeline_robustness":                 {"v14": "VK_FEAT_V14_PIPE_ROBUSTNESS"},
    "VK_KHR_shader_subgroup_rotate":              {"v14": "VK_FEAT_V14_SUBGROUP_ROTATE"},
    "VK_KHR_shader_float_controls2":              {"v14": "VK_FEAT_V14_FLOAT_CONTROLS2"},
    "VK_KHR_shader_expect_assume":                {"v14": "VK_FEAT_V14_EXPECT_ASSUME"},
    "VK_KHR_line_rasterization":                  {"v14": "VK_FEAT_V14_LINE_RASTER"},
    "VK_KHR_dynamic_rendering_local_read":        {"v14": "VK_FEAT_V14_DYN_RENDER_LOCAL_READ"},
    "VK_KHR_vertex_attribute_divisor":            {"v14": "VK_FEAT_V14_VTX_ATTR_DIVISOR"},
    "VK_KHR_maintenance5":                        {"v14": "VK_FEAT_V14_MAINTENANCE5"},
    "VK_KHR_maintenance6":                        {"v14": "VK_FEAT_V14_MAINTENANCE6"},
    "VK_EXT_host_image_copy":                     {"v14": "VK_FEAT_V14_HOST_IMAGE_COPY"},
    "VK_KHR_push_descriptor":                     {"v14": "VK_FEAT_V14_PUSH_DESCRIPTOR"},
    "VK_KHR_index_type_uint8":                    {"v14": "VK_FEAT_V14_INDEX_TYPE_UINT8"},
}

# Non-promoted (WSI, debug, pre-promotion EXT aliases, RT, Mesh, Metal 4, NVX)
# extensions implemented by Blacksmith. Exact spec_version & depends are pulled
# straight from vk.xml — never duplicated here.
NON_PROMOTED_EXT_GATES: dict[str, dict[str, str | int]] = {
    # WSI & Debug
    "VK_KHR_surface":                             {},
    "VK_KHR_win32_surface":                       {},
    "VK_KHR_external_memory_win32":               {},
    "VK_KHR_swapchain":                           {},
    "VK_KHR_get_surface_capabilities2":           {},
    "VK_EXT_swapchain_colorspace":                {},
    "VK_EXT_debug_utils":                         {},
    "VK_EXT_debug_report":                        {},
    "VK_EXT_memory_budget":                       {},
    # Pre-promotion EXT aliases tracking their promoted live feature bits
    "VK_EXT_buffer_device_address":               {"v12": "VK_FEAT_V12_BUFFER_DEVICE_ADDR"},
    "VK_EXT_vertex_attribute_divisor":            {"v14": "VK_FEAT_V14_VTX_ATTR_DIVISOR"},
    "VK_EXT_index_type_uint8":                    {"v14": "VK_FEAT_V14_INDEX_TYPE_UINT8"},
    "VK_EXT_load_store_op_none":                  {},
    "VK_EXT_line_rasterization":                  {"v14": "VK_FEAT_V14_LINE_RASTER"},
    "VK_EXT_dynamic_rendering_unused_attachments": {"v14": "VK_FEAT_V14_DYN_RENDER_UNUSED_ATT"},
    # Hardware-gated optional extensions (all driven by kDqFeatTable -> feat_v14)
    "VK_EXT_mesh_shader":                         {"v14": "VK_FEAT_V14_MESH_SHADER"},
    "VK_EXT_transform_feedback":                  {"v14": "VK_FEAT_V14_TRANSFORM_FEEDBACK"},
    "VK_KHR_deferred_host_operations":            {"v14": "VK_FEAT_V14_RAY_TRACING"},
    "VK_KHR_acceleration_structure":              {"v14": "VK_FEAT_V14_RAY_TRACING"},
    "VK_KHR_ray_query":                           {"v14": "VK_FEAT_V14_RAY_TRACING"},
    "VK_KHR_ray_tracing_pipeline":                {"v14": "VK_FEAT_V14_RAY_TRACING_PIPE"},
    "VK_KHR_ray_tracing_maintenance1":            {"v14": "VK_FEAT_V14_RAY_TRACING_MAINT1"},
    "VK_KHR_ray_tracing_position_fetch":          {"v14": "VK_FEAT_V14_RAY_TRACING_POS_FETCH"},
    "VK_KHR_pipeline_library":                    {"v14": "VK_FEAT_V14_RAY_TRACING_PIPE"},
    "VK_EXT_sample_locations":                    {"v14": "VK_FEAT_V14_SAMPLE_LOCS"},
    "VK_EXT_image_view_min_lod":                  {"v14": "VK_FEAT_V14_IMAGE_VIEW_MIN_LOD"},
    "VK_EXT_shader_atomic_float":                 {"v14": "VK_FEAT_V14_ATOMIC_FLOAT_F32"},
    "VK_EXT_shader_atomic_float2":                {"v14": "VK_FEAT_V14_ATOMIC_FLOAT2_F32"},
    "VK_EXT_depth_clip_enable":                   {"v14": "VK_FEAT_V14_DEPTH_CLIP_ENABLE"},
    "VK_EXT_robustness2":                         {"v14": "VK_FEAT_V14_ROBUSTNESS2_BUF"},
    "VK_EXT_mutable_descriptor_type":             {"v14": "VK_FEAT_V14_MUTABLE_DESC_TYPE"},
    # Opt-in NVIDIA spoof extensions
    "VK_NVX_binary_import":                       {"fake_nv": 1},
    "VK_NVX_image_view_handle":                   {"fake_nv": 1},
}


def find_vk_xml() -> str | None:
    cands = []
    env_xml = os.environ.get("VK_XML", "").strip()
    if env_xml:
        cands.append(env_xml)
    sdk_root = os.environ.get("VULKAN_SDK_ROOT", "").strip()
    if sdk_root:
        cands.append(os.path.join(sdk_root, "share", "vulkan", "registry", "vk.xml"))
    home = os.path.expanduser("~")
    cands.extend(sorted(
        glob.glob(os.path.join(home, "VulkanSDK", "*", "macOS", "share", "vulkan", "registry", "vk.xml")),
        reverse=True,
    ))
    for prefix in (os.environ.get("HOMEBREW_PREFIX", "").strip(), "/opt/homebrew", "/usr/local"):
        if prefix:
            cands.append(os.path.join(prefix, "share", "vulkan", "registry", "vk.xml"))
    here = os.path.dirname(os.path.abspath(__file__))
    cands.append(os.path.abspath(os.path.join(here, "..", "..", "..", "tools", "vk-gl-cts", "external", "vulkan-docs", "src", "xml", "vk.xml")))
    cands.append(os.path.abspath(os.path.join(here, "..", "..", "..", "deps", "fex-2611.1", "External", "Vulkan-Headers", "registry", "vk.xml")))
    for p in cands:
        if os.path.isfile(p):
            return p
    return None


def simplify_depends_for_v14(expr: str, available: set[str]) -> list[str]:
    """Parse a vk.xml `depends` boolean expression (+ = AND, , = OR), fold
    VK_VERSION_1_0..1_4 to True, and return the required runtime extension names.
    Raises ValueError if the dependency expression cannot be satisfied."""
    if not expr or not expr.strip():
        return []
    tokens = re.findall(r"[A-Za-z0-9_]+|[()+,]", expr.strip())
    pos = [0]

    # Representation:
    #   True   -> trivially satisfied (e.g., via VK_VERSION_1_x)
    #   False  -> unsatisfiable
    #   list[str] -> conjunction (AND) of required extension names
    def parse_or():
        alts = [parse_and()]
        while pos[0] < len(tokens) and tokens[pos[0]] == ",":
            pos[0] += 1
            alts.append(parse_and())
        if any(a is True for a in alts):
            return True
        valid = [a for a in alts if a is not False]
        if not valid:
            return False
        # Pick the satisfiable alternative with the fewest dependencies.
        valid.sort(key=lambda xs: (len(xs), xs))
        return valid[0]

    def parse_and():
        terms = [parse_atom()]
        while pos[0] < len(tokens) and tokens[pos[0]] == "+":
            pos[0] += 1
            terms.append(parse_atom())
        if any(t is False for t in terms):
            return False
        req: list[str] = []
        for t in terms:
            if t is True:
                continue
            for name in t:
                if name not in req:
                    req.append(name)
        return True if not req else req

    def parse_atom():
        if pos[0] >= len(tokens):
            return False
        tok = tokens[pos[0]]
        if tok == "(":
            pos[0] += 1
            v = parse_or()
            if pos[0] < len(tokens) and tokens[pos[0]] == ")":
                pos[0] += 1
            return v
        pos[0] += 1
        if tok in CORE_PROMO_VERSIONS:
            return True
        if tok in available:
            return [tok]
        return False

    res = parse_or()
    if res is False:
        raise ValueError(f"unsatisfiable vk.xml depends expression '{expr}'")
    if res is True:
        return []
    return res


def extract_spec_version(ext_elem: ET.Element) -> int:
    for req in ext_elem.findall("./require"):
        for en in req.findall("./enum"):
            ename = en.get("name") or ""
            if ename.endswith("_SPEC_VERSION") and en.get("value"):
                return int(en.get("value"))
    return 1


def build_registry(vk_xml_path: str) -> tuple[list[dict], list[int]]:
    """Build deterministic ordered registry entries + flat dependency index table."""
    root = ET.parse(vk_xml_path).getroot()
    xml_exts: dict[str, ET.Element] = {}
    for ext in root.findall("./extensions/extension"):
        supp = (ext.get("supported") or "").split(",")
        if "vulkan" not in supp or "disabled" in supp:
            continue
        xml_exts[ext.get("name") or ""] = ext

    selected: list[tuple[str, ET.Element, dict[str, str | int]]] = []
    seen: set[str] = set()

    # 1. Auto-discover ALL Core 1.1-1.4 promoted extensions from vk.xml
    for name in sorted(xml_exts.keys()):
        ext = xml_exts[name]
        promo = ext.get("promotedto") or ""
        if promo not in CORE_PROMO_VERSIONS:
            continue
        if name in UNSUPPORTED_PROMOTED_EXTS:
            continue
        gate = PROMOTED_FEAT_GATES.get(name, {})
        selected.append((name, ext, gate))
        seen.add(name)

    # 2. Add explicitly supported non-promoted (WSI, debug, RT, Mesh, EXT aliases, NVX)
    for name in sorted(NON_PROMOTED_EXT_GATES.keys()):
        if name in seen:
            continue
        if name not in xml_exts:
            raise ValueError(f"NON_PROMOTED_EXT_GATES entry '{name}' not found in {vk_xml_path}")
        selected.append((name, xml_exts[name], NON_PROMOTED_EXT_GATES[name]))
        seen.add(name)

    # Deterministic order: instance extensions first (sorted), then device extensions (sorted)
    selected.sort(key=lambda item: (0 if item[1].get("type") == "instance" else 1, item[0]))
    idx_by_name = {name: i for i, (name, _, _) in enumerate(selected)}

    entries: list[dict] = []
    flat_deps: list[int] = []
    for name, ext, gate in selected:
        dep_names = simplify_depends_for_v14(ext.get("depends") or "", seen)
        dep_offset = len(flat_deps)
        for d in dep_names:
            flat_deps.append(idx_by_name[d])
        entries.append({
            "name":            name,
            "spec_version":    extract_spec_version(ext),
            "is_device":       1 if ext.get("type") == "device" else 0,
            "req_fake_nv":     int(gate.get("fake_nv", 0)),
            "dep_offset":      dep_offset,
            "dep_count":       len(dep_names),
            "req_core_flags":  str(gate.get("core_flags", "0u")),
            "req_hw_features": str(gate.get("hw_features", "0u")),
            "req_feat_core":   str(gate.get("feat_core", "0ull")),
            "req_feat_v11":    str(gate.get("v11", "0u")),
            "req_feat_v12":    str(gate.get("v12", "0u")),
            "req_feat_v13":    str(gate.get("v13", "0u")),
            "req_feat_v14":    str(gate.get("v14", "0u")),
        })
    return entries, flat_deps


def emit_c_source(entries: list[dict], flat_deps: list[int], vk_xml_path: str) -> str:
    n_inst = sum(1 for e in entries if e["is_device"] == 0)
    n_dev = sum(1 for e in entries if e["is_device"] == 1)
    lines = [
        "/* AUTO-GENERATED by scripts/gen_vk_ext_registry.py from Khronos vk.xml — DO NOT EDIT. */",
        f"/* Source registry: {os.path.basename(vk_xml_path)} ({n_inst} instance + {n_dev} device entries) */",
        '#include "p_vk_ext_registry.h"',
        '#include "bs_abi_vk_wire.h"',
        "",
        f'_Static_assert({n_inst}u <= VK_WIRE_MAX_INST_EXTS, "instance extension registry exceeds VK_WIRE_MAX_INST_EXTS");',
        f'_Static_assert({n_dev}u <= VK_WIRE_MAX_DEV_EXTS, "device extension registry exceeds VK_WIRE_MAX_DEV_EXTS");',
        "",
        "const uint16_t k_p_vk_ext_deps[] = {",
    ]
    if flat_deps:
        lines.append("    " + ", ".join(f"{d}u" for d in flat_deps) + ",")
    else:
        lines.append("    0u,")
    lines.append("};")
    lines.append("")
    lines.append("const p_vk_ext_desc_t k_p_vk_ext_registry[] = {")
    for e in entries:
        lines.append(
            f'    {{ "{e["name"]}", {e["spec_version"]}u, {e["is_device"]}u, {e["req_fake_nv"]}u, '
            f'{e["dep_offset"]}u, {e["dep_count"]}u, {e["req_core_flags"]}, {e["req_hw_features"]}, '
            f'{e["req_feat_core"]}, {e["req_feat_v11"]}, {e["req_feat_v12"]}, {e["req_feat_v13"]}, {e["req_feat_v14"]} }},'
        )
    lines.append("};")
    lines.append("")
    lines.append(f"const uint32_t k_p_vk_ext_registry_count = {len(entries)}u;")
    lines.append("")
    return "\n".join(lines)


def run_self_test() -> None:
    avail = {"VK_KHR_surface", "VK_KHR_deferred_host_operations", "VK_KHR_shader_float_controls"}
    assert simplify_depends_for_v14("VK_KHR_get_physical_device_properties2,VK_VERSION_1_1", avail) == []
    assert simplify_depends_for_v14(
        "((VK_VERSION_1_1+VK_EXT_descriptor_indexing+VK_KHR_buffer_device_address),VK_VERSION_1_2)+VK_KHR_deferred_host_operations",
        avail,
    ) == ["VK_KHR_deferred_host_operations"]
    assert simplify_depends_for_v14("VK_VERSION_1_1+VK_KHR_shader_float_controls", avail) == [
        "VK_KHR_shader_float_controls"
    ]
    try:
        simplify_depends_for_v14("VK_KHR_missing_ext", avail)
        raise AssertionError("expected ValueError for missing dependency")
    except ValueError:
        pass
    print("[PASS] gen_vk_ext_registry self-test verified (AST fold, multi-term AND/OR, missing-dep error)")


def main() -> None:
    if "--self-test" in sys.argv:
        run_self_test()
        return
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <out_c_path> | --self-test")
    vk_xml = find_vk_xml()
    if not vk_xml:
        sys.exit("[FAIL] gen_vk_ext_registry.py: Khronos vk.xml not found!")
    entries, flat_deps = build_registry(vk_xml)
    src = emit_c_source(entries, flat_deps, vk_xml)
    out_path = sys.argv[1]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    # Write only if contents changed so incremental builds stay fast.
    if os.path.isfile(out_path):
        if open(out_path, encoding="utf-8").read() == src:
            return
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)


if __name__ == "__main__":
    main()
