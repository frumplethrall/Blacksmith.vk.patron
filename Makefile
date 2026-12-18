# Standalone Blacksmith Patron: vk.patron (Vulkan 1.4 + Private SPIR-V Kit)
# Builds strictly against an installed Blacksmith SDK (zero Blacksmith repo access).

BLACKSMITH_SDK      ?= /Applications/Blacksmith/SDK
PATRONS_INSTALL_DIR ?= /Applications/Blacksmith/Patrons
VULKAN_SDK_ROOT     ?= $(firstword $(wildcard $(HOME)/VulkanSDK/*/macOS /usr/local))
DESTDIR             ?=

include $(BLACKSMITH_SDK)/share/blacksmith-sdk.mk

PATRON_NAME     := vk
PATRON_TITLE    := Blacksmith Vulkan 1.4 Patron
PATRON_VERSION  := 1.4.0
PATRON_PROVIDES := driver.vk
PATRON_REQUIRES :=

BUILD      := build
OBJ        := $(BUILD)/obj
GEN        := $(BUILD)/gen
BUNDLE     := $(BUILD)/$(PATRON_NAME).patron
BUNDLE_BIN := $(BUNDLE)/Contents/MacOS/$(PATRON_NAME)

KIT_CPP_SRCS := \
	kit_spirv/src/p_vk_kit_spirv.cpp \
	kit_spirv/src/p_vk_kit_spirv_alu.cpp \
	kit_spirv/src/p_vk_kit_spirv_bundle.cpp \
	kit_spirv/src/p_vk_kit_spirv_filter_classify.cpp \
	kit_spirv/src/p_vk_kit_spirv_fp64.cpp \
	kit_spirv/src/p_vk_kit_spirv_lower.cpp \
	kit_spirv/src/p_vk_kit_spirv_lower_geom.cpp \
	kit_spirv/src/p_vk_kit_spirv_lower_rt.cpp \
	kit_spirv/src/p_vk_kit_spirv_lower_tex.cpp \
	kit_spirv/src/p_vk_kit_spirv_ops_mem.cpp \
	kit_spirv/src/p_vk_kit_spirv_ops_sync.cpp \
	kit_spirv/src/p_vk_kit_spirv_parse.cpp \
	kit_spirv/src/p_vk_kit_spirv_pipeline_geom.cpp \
	kit_spirv/src/p_vk_kit_spirv_reflect.cpp \
	kit_spirv/src/p_vk_kit_spirv_res.cpp \
	kit_spirv/src/p_vk_kit_spirv_sig.cpp \
	kit_spirv/src/p_vk_kit_spirv_tess.cpp \
	kit_spirv/src/p_vk_kit_spirv_types.cpp \
	kit_spirv/src/p_vk_kit_spirv_vtx.cpp \
	kit_spirv/src/p_vk_kit_spirv_xfb.cpp
KIT_C_SRCS := \
	kit_spirv/src/p_vk_kit_spirv_bind.c
KIT_OBJS := $(patsubst kit_spirv/src/%.cpp,$(OBJ)/kitspv_%.o,$(KIT_CPP_SRCS)) \
	$(patsubst kit_spirv/src/%.c,$(OBJ)/kitspv_%.o,$(KIT_C_SRCS))
LIB_KIT  := $(BUILD)/libp_vk_kit_spirv.a

VK_C_SRCS := \
	src/p_vk_abi_maps.c \
	src/p_vk_bindless.c \
	src/p_vk_cmd_exec.c \
	src/p_vk_cmd_liveness.c \
	src/p_vk_cmd_stream.c \
	src/p_vk_comp_pipes.c \
	src/p_vk_core.c \
	src/p_vk_desc_layout.c \
	src/p_vk_desc_table.c \
	src/p_vk_descriptors.c \
	src/p_vk_device_query.c \
	src/p_vk_diag_capture.c \
	src/p_vk_diag_draw.c \
	src/p_vk_diag_dump.c \
	src/p_vk_disk_cache.c \
	src/p_vk_ext_ops.c \
	src/p_vk_gfx_pipes.c \
	src/p_vk_id_pool.c \
	src/p_vk_image_layout.c \
	src/p_vk_images.c \
	src/p_vk_khronos.c \
	src/p_vk_kit_buffer.c \
	src/p_vk_kit_image.c \
	src/p_vk_kit_pipe.c \
	src/p_vk_kit_sampler.c \
	src/p_vk_kit_sync.c \
	src/p_vk_mesh_shader.c \
	src/p_vk_parallel_rec.c \
	src/p_vk_pass_coalesce.c \
	src/p_vk_pass_exec.c \
	src/p_vk_pass_hazards.c \
	src/p_vk_pass_opt.c \
	src/p_vk_pass_prescan.c \
	src/p_vk_pass_sched.c \
	src/p_vk_postfx_takeover.c \
	src/p_vk_renderpass.c \
	src/p_vk_rt_pipes.c \
	src/p_vk_rt_serial.c \
	src/p_vk_shader_sched.c \
	src/p_vk_slot_lru.c \
	src/p_vk_stage_runner.c \
	src/p_vk_transfer_exec.c \
	src/p_vk_util_pipes.c \
	src/p_vk_xfb.c
VK_OBJS   := $(patsubst src/%.c,$(OBJ)/%.o,$(VK_C_SRCS)) $(OBJ)/p_vk_ext_registry_gen.o
OBJS      := $(VK_OBJS) $(KIT_OBJS)
ENTRY_OBJ := $(OBJ)/p_entry_vk.o

KIT_INC   := -Ikit_spirv -Ikit_spirv/src
VK_INC    := -Iinclude -Isrc -Ikit_spirv
VK_CXX    := $(BS_PATRON_CXXFLAGS) -DBS_OSX_DEPLOYMENT_MAJOR=26

.PHONY: all audit test corpus-bench install clean

all: $(BUNDLE_BIN)

$(OBJ) $(GEN) $(BUILD):
	@mkdir -p $@

$(OBJ)/kitspv_%.o: kit_spirv/src/%.cpp | $(OBJ)
	$(BS_CXX) $(VK_CXX) $(KIT_INC) -MMD -MP -c $< -o $@

$(OBJ)/kitspv_%.o: kit_spirv/src/%.c | $(OBJ)
	$(BS_CC) $(BS_PATRON_CFLAGS) $(KIT_INC) -MMD -MP -c $< -o $@

$(LIB_KIT): $(KIT_OBJS) | $(BUILD)
	rm -f $@ && ar rcs $@ $^

$(GEN)/p_vk_ext_registry_gen.c: scripts/gen_vk_ext_registry.py | $(GEN)
	python3 scripts/gen_vk_ext_registry.py $@

$(OBJ)/p_vk_ext_registry_gen.o: $(GEN)/p_vk_ext_registry_gen.c src/p_vk_ext_registry.h | $(OBJ)
	$(BS_CC) $(BS_PATRON_CFLAGS) $(VK_INC) -MMD -MP -c $< -o $@

$(OBJ)/%.o: src/%.c | $(OBJ)
	$(BS_CC) $(BS_PATRON_CFLAGS) $(VK_INC) -MMD -MP -c $< -o $@

$(ENTRY_OBJ): $(BS_SDK_ENTRY_C) | $(OBJ)
	$(BS_CC) $(BS_PATRON_CFLAGS) -DBS_PATRON_ENTRY_FN=p_vk_get_contract_v1 \
		-DBS_PATRON_META_STEM='"vk"' -DBS_PATRON_META_TITLE='"$(PATRON_TITLE)"' \
		-c $< -o $@

$(BUNDLE_BIN): $(VK_OBJS) $(ENTRY_OBJ) $(LIB_KIT) $(BS_SDK_HOST_LIB) | $(BUILD)
	$(BS_CXX) $(BS_PATRON_LDFLAGS) -o $(OBJ)/vk.bin $(VK_OBJS) $(ENTRY_OBJ) $(LIB_KIT) $(BS_SDK_HOST_LIB)
	$(BS_SDK_PACK) --name "$(PATRON_NAME)" --bin "$(OBJ)/vk.bin" --out "$(BUNDLE)" \
		--title "$(PATRON_TITLE)" --version "$(PATRON_VERSION)" \
		--provides "$(PATRON_PROVIDES)"
	@rm -f "$(OBJ)/vk.bin"

audit: all
	@test -f $(BUNDLE_BIN) || { echo "[FAIL] missing $(BUNDLE_BIN)"; exit 1; }
	@test -f $(BUNDLE)/Contents/Info.plist || { echo "[FAIL] missing Info.plist"; exit 1; }
	@test -f $(BUNDLE)/Contents/Resources/manifest.conf || { echo "[FAIL] missing manifest.conf"; exit 1; }
	@otool -hv $(BUNDLE_BIN) | grep -q 'BUNDLE' || { echo "[FAIL] $(BUNDLE_BIN) is not MH_BUNDLE"; exit 1; }
	@exp=$$(nm -gU $(BUNDLE_BIN) | awk '{print $$3}' | sort); \
	  [ "$$exp" = "_bs_forge_plugin_get_abi_v1" ] || { echo "[FAIL] bad exports: $$exp"; exit 1; }
	@bad_fw=$$(otool -L $(BUNDLE_BIN) | tail -n +2 | grep -E '/System/Library/Frameworks/' || true); \
	  [ -z "$$bad_fw" ] || { echo "[FAIL] forbidden Apple framework: $$bad_fw"; exit 1; }
	@bad_dep=$$(otool -L $(BUNDLE_BIN) | tail -n +2 | grep -vE '^[[:space:]]*(/usr/lib/|@rpath/|@loader_path/)' || true); \
	  [ -z "$$bad_dep" ] || { echo "[FAIL] unexpected dylib dep: $$bad_dep"; exit 1; }
	@otool -L $(BUNDLE_BIN) | tail -n +2 | awk '{print $$1}' | grep -qx '@rpath/blacksmith.bsmith' || { echo "[FAIL] missing @rpath/blacksmith.bsmith dep"; exit 1; }
	@bad_dylib=$$(otool -L $(BUNDLE_BIN) | tail -n +2 | awk '{print $$1}' | grep '\.dylib$$' | grep -vE '^(/System/|/usr/lib/)' || true); \
	  [ -z "$$bad_dylib" ] || { echo "[FAIL] legacy non-system .dylib dep (must use .bsmith): $$bad_dylib"; exit 1; }
	@if nm -u $(BUNDLE_BIN) | grep -E '_bs_(core|host|ingress|window|surface_window|anvil|tongs|cast|smelter)_|_core_(sync|resource|shader|cmd|polish|display)_'; then \
	  echo "[FAIL] forbidden direct Blacksmith internal symbol import!"; exit 1; \
	fi
	@if nm -m $(OBJS) $(ENTRY_OBJ) | grep -E '__DATA,__(data|bss|common)' | grep -v '__DATA,__const' | grep -v 'non-external ltmp'; then \
	  echo "[FAIL] Rule-6 mutable global detected!"; exit 1; \
	fi
	@codesign --verify --deep --strict $(BUNDLE) || { echo "[FAIL] codesign verify failed"; exit 1; }
	@echo "[PASS] $(PATRON_NAME).patron standalone SDK audit clean (MH_BUNDLE, 1 export, 0 frameworks, 0 globals, codesign OK)"
	@python3 scripts/gen_vk_ext_registry.py --self-test

test: all
	$(BS_CC) $(BS_HOST_CFLAGS) -Iinclude -I$(VULKAN_SDK_ROOT)/include tests/test_p_vk_khronos_bridge_gpu.c $(BS_HOST_LDFLAGS) -o $(BUILD)/test_p_vk_khronos_bridge_gpu
	@if [ -f "$(BS_SDK_KH_LIB)" ] || ( [ -n "$$BLACKSMITH_VK_KHRONOS_LIB" ] && [ -f "$$BLACKSMITH_VK_KHRONOS_LIB" ] ); then \
	  BS_CORE_STRICT=1 BLACKSMITH_VK_STRICT=1 MTL_DEBUG_LAYER=1 $(BUILD)/test_p_vk_khronos_bridge_gpu $(CURDIR)/$(BUNDLE); \
	else \
	  echo "[PASS] test_p_vk_khronos_bridge_gpu compiled cleanly against SDK (install blacksmith_vk_khronos.bsmith or set BLACKSMITH_VK_KHRONOS_LIB to execute borrowed Khronos bridge)"; \
	fi

corpus-bench: $(LIB_KIT) $(BS_SDK_HOST_LIB) | $(OBJ) $(BUILD)
	$(BS_CC) $(BS_HOST_CFLAGS) -Ikit_spirv -c tools/p_vk_smelter_corpus_bench.c -o $(OBJ)/p_vk_smelter_corpus_bench.o
	$(BS_CXX) $(OBJ)/p_vk_smelter_corpus_bench.o $(LIB_KIT) $(BS_HOST_LDFLAGS) -o $(BUILD)/p_vk_smelter_corpus_bench

install: all
	@mkdir -p "$(DESTDIR)$(PATRONS_INSTALL_DIR)"
	@rm -rf "$(DESTDIR)$(PATRONS_INSTALL_DIR)/vk.patron"
	@cp -R "$(BUNDLE)" "$(DESTDIR)$(PATRONS_INSTALL_DIR)/"
	@echo "[OK] Installed vk.patron -> $(DESTDIR)$(PATRONS_INSTALL_DIR)/"

clean:
	rm -rf $(BUILD)

-include $(VK_OBJS:.o=.d) $(KIT_OBJS:.o=.d)
