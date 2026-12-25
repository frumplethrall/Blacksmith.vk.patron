# Blacksmith Vulkan 1.4 Patron (`frumplethrall/Blacksmith.vk.patron`)

[![Latest Release](https://img.shields.io/github/v/release/frumplethrall/Blacksmith.vk.patron?display_name=tag&label=Release)](https://github.com/frumplethrall/Blacksmith.vk.patron/releases/latest)

**Blacksmith Vulkan 1.4 Patron (`vk.patron`)** translates Vulkan 1.4 applications and Windows games directly onto Apple Silicon **Metal 4** through [Blacksmith Forge](https://github.com/frumplethrall/Blacksmith.forge)—with native SPIR-V lowering to binary AIR, hardware ray tracing, mesh shaders, dynamic rendering, and descriptor indexing.

Built strictly against the [Blacksmith SDK](https://github.com/frumplethrall/Blacksmith.sdk), `vk.patron` also publishes a shared Vulkan service consumed by higher-level Direct3D translation Patrons (`dxvk.patron` and `vkd3d.patron`), allowing Vulkan, Direct3D 9–11, and Direct3D 12 workloads to share a single Metal 4 device, swapchain, and GPU timeline without MoltenVK.

- **Capabilities Provided:** `driver.vk`, `guest.rpc.vk`
- **Dependencies:** Standalone (requires no other Patron)
- **License:** [MIT License](LICENSE)

---

## How It Works

```mermaid
flowchart LR
    Game["Vulkan Game or DXVK / VKD3D\n(Wine vulkan-1.dll or Khronos ICD)"]
    Ing["Shopkeep Ingress\n(Guest Vulkan Channel)"]
    VK["vk.patron (MH_BUNDLE)\nSPIR-V Lowering · Pass Scheduling · Descriptors · RT"]
    Forge["Blacksmith Forge\n(Sealed C23 Doorways)"]
    MTL["Apple Silicon Metal 4\nSmelter AIR · Tongs · Anvil TBDR · Core Lanes"]

    Game --> Ing
    Ing --> VK
    VK --> Forge
    Forge --> MTL
```

- **Direct SPIR-V to Binary AIR:** Decodes Vulkan SPIR-V into neutral shader modules and hands them to Blacksmith Smelter, emitting binary Apple Metal 4 AIR with no SPIRV-Cross and no runtime shader text generation.
- **Shared Vulkan Bridge:** Exposes a single shared Vulkan device and timeline for Direct3D translation Patrons, avoiding duplicate engine instances or external translation shims.
- **Frame Diagnostics:** Integrates live frame capture (`Ctrl+Cmd+K`) directly into active Nibbler `.nibble` diagnostic archives.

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
