# Blacksmith Vulkan 1.4 Patron (`frumplethrall/Blacksmith.vk.patron`)

The **Vulkan 1.4 Patron (`vk.patron`)** translates Vulkan 1.4 applications and Windows games directly onto Apple Silicon **Metal 4** — featuring native SPIR-V lowering via Blacksmith's Smelter AIR compiler, Hardware Ray Tracing (`VK_KHR_ray_tracing_pipeline` & `VK_KHR_ray_query`), Mesh Shaders (`VK_EXT_mesh_shader`), dynamic rendering, descriptor indexing, and a borrowed Khronos bridge consumed by `dxvk.patron` and `vkd3d.patron`.

- **Patron Version:** `0.2.3.1` (Minimum Blacksmith SDK: `0.4.4.0`, `sdk_abi = 1`)
- **Provides:** `driver.vk`, `guest.rpc.vk`
- **Requires:** None (Blacksmith Forge Runtime only)
- **Category:** Graphics Driver *(Recommended)*

---

## How `vk.patron` Works

```mermaid
flowchart LR
    GAME["Vulkan Game or DXVK / VKD3D\n(Wine vulkan-1.dll or Khronos ICD)"]
    ING["Shopkeep Ingress\n(guest.rpc.vk Channel)"]
    VK["vk.patron (MH_BUNDLE)\nSPIR-V Kit · Pass Sched · Descriptors · RT · Images"]
    FG["Blacksmith Forge Doorways\nshader · pso · binding · frame · resource · display · sync"]
    MTL["Apple Silicon Metal 4\nSmelter AIR · Tongs Tier-2 · Anvil TBDR · Core Lanes"]

    GAME --> ING
    ING --> VK
    VK --> FG
    FG --> MTL
```

- **Zero SPIRV-Cross & Zero Runtime MSL:** `vk.patron`'s private SPIR-V Kit (`kit_spirv/`) decodes Vulkan SPIR-V into neutral shader modules and hands them to Forge's `"forge.shader.v1"` doorway, where Smelter emits binary Apple Metal 4 AIR `.metallib` shaders directly.
- **Borrowed Vulkan Bridge (`"vk.v1"`):** Publishes `p_vk_service_v1_t` so `dxvk.patron` (D3D9–D3D11) and `vkd3d.patron` (D3D12) share one Metal 4 device, swapchain, and GPU timeline without double-booting Blacksmith or shipping MoltenVK.
- **Built-In Diagnostics:** Supports `Ctrl+Cmd+K` live frame capture tucked directly into the active Nibbler `.nibble` archive.

---

## Installing (Players)

- **Recommended (1-Click):** Open [Blacksmith](https://github.com/frumplethrall/Blacksmith) → **03 PATRONS** → click **Install** (or **Update**) next to **Blacksmith Vulkan 1.4 Patron**.
- **Manual:** Download `vk.patron.zip` from [Releases](https://github.com/frumplethrall/Blacksmith.vk.patron/releases), unzip `vk.patron`, and drop it into `~/Library/Application Support/Blacksmith/Patrons/`.

---

## Building, Auditing & Testing (Developers)

Built strictly against an installed **[Blacksmith SDK](https://github.com/frumplethrall/Blacksmith.sdk)** (`BLACKSMITH_SDK`, default `~/Library/Application Support/Blacksmith/SDK`) with zero access to `Blacksmith.forge` source:

```sh
make               # build signed build/vk.patron (MH_BUNDLE)
make audit         # verify MH_BUNDLE, 1 export, 0 frameworks, 0 globals, deep codesign
make test          # run Vulkan 1.4 GPU & SPIR-V kit test suites (MTL_DEBUG_LAYER=1)
make corpus-bench  # run Smelter SPIR-V corpus compilation benchmark
make release       # stage verified Release Build/Patrons/vk.patron
make install       # install into ~/Library/Application Support/Blacksmith/Patrons/
```

---

## Valid Source & Releases

This repository ships a verified `blacksmith-source.json` (`kind = "patron"`) stamped with live SHA-256 digests on every GitHub Release so Blacksmith can detect updates automatically and verify integrity before installing.
