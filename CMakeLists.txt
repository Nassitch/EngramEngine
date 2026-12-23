cmake_minimum_required(VERSION 3.28)

project(engram LANGUAGES C CXX)

option(ENGRAM_ENABLE_CUDA "Build CUDA backend, kernels, and GPU tests" ON)
option(ENGRAM_BUILD_TESTS "Build Engram Engine test targets" ON)
option(ENGRAM_BUILD_CLI "Build Engram Engine CLI binary" ON)
option(ENGRAM_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on Engram Engine targets" OFF)
option(ENGRAM_STATIC_CUDA "Link CUDA runtime, cuBLASLt, libstdc++, and libgcc statically" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(ENGRAM_HAS_SM120A_ENABLED OFF)
if(ENGRAM_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
  endif()
  find_package(CUDAToolkit REQUIRED)
  set(ENGRAM_CUDART CUDA::cudart)
  set(ENGRAM_CUBLASLT CUDA::cublasLt)
  if(ENGRAM_STATIC_CUDA)
    set(ENGRAM_CUDART CUDA::cudart_static)
    set(ENGRAM_CUBLASLT CUDA::cublasLt_static)
  endif()

  set(_engram_120a_archs)
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_arch MATCHES "^(12[01])(a|f)?(-(real|virtual))?$")
      list(APPEND _engram_120a_archs ${CMAKE_MATCH_1})
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _engram_120a_archs)
  if(_engram_120a_archs AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(ENGRAM_HAS_SM120A_ENABLED ON)
  endif()
endif()

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/Zc:__cplusplus;/bigobj>")
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

find_package(Threads REQUIRED)
add_subdirectory(third_party)

function(engram_apply_warnings target)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    return()
  endif()
  if(MSVC)
    set(_msvc_flags /W4 /utf-8 /Zc:preprocessor /Zc:__cplusplus /bigobj /wd4100 /wd4244 /wd4267 /wd4324 /we4715)
    if(ENGRAM_WARNINGS_AS_ERRORS)
      list(APPEND _msvc_flags /WX)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_msvc_flags}>")
  else()
    set(_cxx_flags -Wall -Wextra -Wno-missing-field-initializers -Werror=switch -Werror=return-type -Wformat -Wformat-security -Woverloaded-virtual)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      list(APPEND _cxx_flags -Wno-dangling-reference)
      if(CMAKE_CXX_FLAGS MATCHES "-fsanitize=" OR CMAKE_CXX_FLAGS_RELWITHDEBINFO MATCHES "-fsanitize=")
        list(APPEND _cxx_flags -Wno-maybe-uninitialized)
      endif()
    endif()
    if(ENGRAM_WARNINGS_AS_ERRORS)
      list(APPEND _cxx_flags -Werror)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_cxx_flags}>")
    if(NOT CMAKE_CXX_FLAGS MATCHES "-fsanitize=" AND NOT CMAKE_CXX_FLAGS_RELWITHDEBINFO MATCHES "-fsanitize=")
      if(target MATCHES "^test_")
        set(_frame_limit 65536)
      else()
        set(_frame_limit 32768)
      endif()
      target_compile_options(${target} PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-Wframe-larger-than=${_frame_limit}>"
      )
    endif()
  endif()
  if(ENGRAM_ENABLE_CUDA)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:--Werror=cross-execution-space-call>"
      "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-lineinfo>"
      "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:--ptxas-options=--warn-on-local-memory-usage>"
    )
    if(MSVC)
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj>"
      )
    else()
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror=return-type,-Werror=switch,-Werror=unused-function>"
      )
    endif()
  endif()
endfunction()

function(engram_link target vis)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    target_link_libraries(${target} INTERFACE ${ARGN})
  else()
    target_link_libraries(${target} ${vis} ${ARGN})
  endif()
endfunction()

function(engram_configure_120a_target target)
  set_target_properties(${target} PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
    if((CMAKE_VERSION VERSION_GREATER_EQUAL "3.31.8" AND CMAKE_VERSION VERSION_LESS "4.0") OR
       CMAKE_VERSION VERSION_GREATER_EQUAL "4.0.2")
      set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "120f-real")
    else()
      set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES OFF)
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120f,code=sm_120f>"
      )
    endif()
  elseif(CMAKE_VERSION VERSION_LESS "3.31")
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES OFF)
    foreach(_a IN LISTS _engram_120a_archs)
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_a}a,code=sm_${_a}a>"
      )
    endforeach()
  else()
    set(_engram_120_real_archs)
    foreach(_a IN LISTS _engram_120a_archs)
      list(APPEND _engram_120_real_archs "${_a}a-real")
    endforeach()
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "${_engram_120_real_archs}")
  endif()
  engram_apply_warnings(${target})
endfunction()

macro(engram_static_library name)
  set(_engram_sources ${ARGN})
  set(_engram_120a_sources ${_engram_sources})
  list(FILTER _engram_sources EXCLUDE REGEX "_120a\\.cu$")
  list(FILTER _engram_120a_sources INCLUDE REGEX "_120a\\.cu$")

  add_library(${name} STATIC ${_engram_sources})
  target_include_directories(${name} PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
  )
  engram_apply_warnings(${name})
  if(_engram_120a_sources AND ENGRAM_HAS_SM120A_ENABLED)
    add_library(${name}_120a OBJECT ${_engram_120a_sources})
    target_include_directories(${name}_120a PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
    engram_configure_120a_target(${name}_120a)
    if(TARGET engram_core_cuda)
      target_link_libraries(${name}_120a PRIVATE engram_core_cuda)
    endif()
    target_sources(${name} PRIVATE $<TARGET_OBJECTS:${name}_120a>)
  endif()
endmacro()

macro(engram_library name dir)
  set(_engram_patterns "${PROJECT_SOURCE_DIR}/${dir}/*.cpp")
  if(ENGRAM_ENABLE_CUDA)
    list(APPEND _engram_patterns "${PROJECT_SOURCE_DIR}/${dir}/*.cu")
  endif()
  file(GLOB _engram_glob_sources CONFIGURE_DEPENDS ${_engram_patterns})
  if(_engram_glob_sources)
    engram_static_library(${name} ${_engram_glob_sources})
  else()
    add_library(${name} INTERFACE)
    target_include_directories(${name} INTERFACE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
  endif()
endmacro()

engram_static_library(engram_core_host
  src/core/checkpoint.cpp
  src/core/gguf.cpp
  src/core/layout.cpp
  src/core/load_plan.cpp
  src/core/log.cpp
  src/core/os/cpu.cpp
  src/core/os/direct_io.cpp
  src/core/os/fs.cpp
  src/core/os/iommu.cpp
  src/core/os/mapped.cpp
  src/core/os/mem.cpp
  src/core/os/net.cpp
  src/core/os/proc.cpp
  src/core/os/term.cpp
  src/core/os/tls.cpp
  src/core/pack_v3.cpp
  src/core/perf.cpp
  src/core/safetensors.cpp
  src/core/url.cpp
)
engram_link(engram_core_host PUBLIC Threads::Threads)
engram_link(engram_core_host PRIVATE spdlog::spdlog nlohmann_json::nlohmann_json)
if(UNIX AND NOT APPLE)
  engram_link(engram_core_host PRIVATE ${CMAKE_DL_LIBS})
endif()
if(WIN32)
  engram_link(engram_core_host PRIVATE ws2_32 secur32 crypt32)
endif()

engram_static_library(engram_edit_host
  src/edit/parse.cpp
)
engram_link(engram_edit_host PUBLIC engram_core_host)

engram_static_library(engram_weights
  src/weights/policy.cpp
  src/weights/repack_moe.cpp
  src/weights/repack_rtr.cpp
)
engram_link(engram_weights PUBLIC engram_core_host)

engram_static_library(engram_gpu_host
  src/gpu/memory_plan.cpp
  src/gpu/profile.cpp
)
engram_link(engram_gpu_host PUBLIC engram_core_host)
engram_link(engram_gpu_host PRIVATE nlohmann_json::nlohmann_json)

engram_static_library(engram_tier_host
  src/tier/disk.cpp
  src/tier/slab.cpp
)
engram_link(engram_tier_host PUBLIC engram_core_host)

engram_static_library(engram_text
  src/text/chat.cpp
  src/text/chat_frame.cpp
  src/text/chat_stream.cpp
  src/text/chat_tool.cpp
  src/text/grammar.cpp
  src/text/jinja.cpp
  src/text/pretokenize.cpp
  src/text/pyjson.cpp
  src/text/tokenizer.cpp
  src/text/unicode.cpp
)
engram_link(engram_text PUBLIC engram_core_host nlohmann_json::nlohmann_json)
engram_link(engram_text PRIVATE engram_utf8proc engram_jinja engram_xgrammar)

engram_static_library(engram_lora_host
  src/lora/keys.cpp
  src/lora/stack.cpp
  src/lora/stack_parse.cpp
)
target_link_libraries(engram_lora_host PUBLIC engram_core_host)
target_link_libraries(engram_lora_host PRIVATE nlohmann_json::nlohmann_json)

engram_static_library(engram_models_common_host
  src/models/common/dflash2/config.cpp
  src/models/common/elastic_vmm_host.cpp
  src/models/common/exl3_host.cpp
  src/models/common/expert_tier_policy.cpp
  src/models/common/host_table.cpp
  src/models/common/logprob_math.cpp
  src/models/common/nvfp4_reorder.cpp
  src/models/common/qcache.cpp
  src/models/common/spec/auto_budget.cpp
  src/models/common/spec/policy.cpp
  src/models/common/spec/suffix.cpp
  src/models/common/spill/avx2.cpp
  src/models/common/spill/avx512.cpp
  src/models/common/spill/host.cpp
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  if(MSVC)
    set(_sep_avx512_flags /arch:AVX512 /D__F16C__=1 /D__AVX512VNNI__=1 /D__AVX512VBMI__=1 /D__AVX512BF16__=1)
    set(_sep_avx2_flags   /arch:AVX2 /D__F16C__=1)
  else()
    set(_sep_avx512_flags -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mf16c -mfma)
    set(_sep_avx2_flags   -mavx2 -mfma -mf16c -mno-avx512f)
  endif()
  set_source_files_properties(src/models/common/spill/avx512.cpp PROPERTIES COMPILE_OPTIONS "${_sep_avx512_flags}")
  set_source_files_properties(src/models/common/spill/avx2.cpp   PROPERTIES COMPILE_OPTIONS "${_sep_avx2_flags}")
endif()
target_link_libraries(engram_models_common_host PUBLIC engram_core_host engram_gpu_host engram_edit_host engram_weights engram_text)
target_link_libraries(engram_models_common_host PRIVATE nlohmann_json::nlohmann_json)

engram_static_library(engram_model_inkling2_host
  src/models/inkling2/load_host.cpp
  src/models/inkling2/names.cpp
  src/models/inkling2/probe.cpp
  src/models/inkling2/prompt.cpp
)
target_link_libraries(engram_model_inkling2_host PUBLIC engram_core_host engram_gpu_host engram_weights engram_text engram_lora_host)
target_link_libraries(engram_model_inkling2_host PRIVATE engram_models_common_host nlohmann_json::nlohmann_json)

engram_static_library(engram_model_qwen35_host
  src/models/qwen35/probe.cpp
  src/models/qwen35/prompt.cpp
)
target_link_libraries(engram_model_qwen35_host PUBLIC engram_core_host engram_gpu_host engram_weights engram_text)
target_link_libraries(engram_model_qwen35_host PRIVATE engram_models_common_host nlohmann_json::nlohmann_json)

engram_static_library(engram_model_qwen4_host
  src/models/qwen4/ple.cpp
  src/models/qwen4/probe.cpp
  src/models/qwen4/prompt.cpp
)
target_link_libraries(engram_model_qwen4_host PUBLIC engram_core_host engram_gpu_host engram_weights engram_text)
target_link_libraries(engram_model_qwen4_host PRIVATE engram_models_common_host nlohmann_json::nlohmann_json)

engram_static_library(engram_model_deepseek_host
  src/models/deepseek/engram_host.cpp
  src/models/deepseek/names.cpp
  src/models/deepseek/probe.cpp
  src/models/deepseek/prompt.cpp
)
target_link_libraries(engram_model_deepseek_host PUBLIC engram_core_host engram_text)
target_link_libraries(engram_model_deepseek_host PRIVATE engram_models_common_host nlohmann_json::nlohmann_json)

engram_static_library(engram_model_nemochonk_host
  src/models/nemochonk/load_host.cpp
  src/models/nemochonk/names.cpp
  src/models/nemochonk/probe.cpp
  src/models/nemochonk/prompt.cpp
  src/models/nemochonk/rtr_experts.cpp
)
target_link_libraries(engram_model_nemochonk_host PUBLIC engram_core_host engram_gpu_host engram_weights engram_text)
target_link_libraries(engram_model_nemochonk_host PRIVATE engram_models_common_host nlohmann_json::nlohmann_json)

engram_static_library(engram_model_muse_glimmer_host
  src/models/muse_glimmer/names.cpp
  src/models/muse_glimmer/probe.cpp
  src/models/muse_glimmer/prompt.cpp
)
target_link_libraries(engram_model_muse_glimmer_host PUBLIC engram_core_host engram_gpu_host engram_weights engram_text)
target_link_libraries(engram_model_muse_glimmer_host PRIVATE engram_models_common_host nlohmann_json::nlohmann_json)

engram_static_library(engram_models_registry_host
  src/models/common/registry.cpp
)
target_link_libraries(engram_models_registry_host PUBLIC engram_models_common_host)
target_link_libraries(engram_models_registry_host PRIVATE
  engram_model_inkling2_host
  engram_model_qwen35_host
  engram_model_qwen4_host
  engram_model_deepseek_host
  engram_model_nemochonk_host
  engram_model_muse_glimmer_host
  nlohmann_json::nlohmann_json
)

engram_library(engram_image src/image)
engram_link(engram_image PUBLIC engram_core_host)
engram_link(engram_image PRIVATE engram_stb engram_webp)

engram_static_library(engram_engine_host
  src/engine/fake.cpp
  src/engine/grammar_async.cpp
  src/engine/kv_hash.cpp
  src/engine/kv_pool.cpp
  src/engine/kv_pool_tier.cpp
  src/engine/kv_pool_vmm.cpp
  src/engine/loop.cpp
  src/engine/loop_decode.cpp
  src/engine/loop_tier.cpp
  src/engine/options.cpp
  src/engine/plan.cpp
  src/engine/scheduler.cpp
)
engram_link(engram_engine_host PUBLIC
  engram_core_host
  engram_gpu_host
  engram_tier_host
  engram_models_common_host
  engram_models_registry_host
  engram_model_inkling2_host
  engram_model_qwen35_host
  engram_model_qwen4_host
  engram_model_deepseek_host
  engram_model_nemochonk_host
  engram_model_muse_glimmer_host
  engram_weights
)

engram_static_library(engram_serve
  src/serve/admin.cpp
  src/serve/anthropic.cpp
  src/serve/reactor.cpp
  src/serve/chat.cpp
  src/serve/completions.cpp
  src/serve/http.cpp
  src/serve/i18n.cpp
  src/serve/metrics.cpp
  src/serve/openai.cpp
  src/serve/openapi.cpp
  src/serve/protocol.cpp
  src/serve/responses.cpp
  src/serve/router.cpp
  src/serve/history.cpp
  src/serve/telemetry.cpp
  src/serve/trace.cpp
)
engram_link(engram_serve PUBLIC engram_engine_host engram_text engram_image nlohmann_json::nlohmann_json)

set(ENGRAM_I18N_LOCALES en zh-CN zh-TW ja ko fr de es)
set(WEB_UI_H "${CMAKE_BINARY_DIR}/generated/serve/web_ui.h")
set(ADMIN_UI_H "${CMAKE_BINARY_DIR}/generated/serve/admin_ui.h")
set(WEB_I18N_H "${CMAKE_BINARY_DIR}/generated/serve/web_i18n.h")
set(_engram_i18n_inputs)
foreach(_loc IN LISTS ENGRAM_I18N_LOCALES)
  list(APPEND _engram_i18n_inputs "${CMAKE_SOURCE_DIR}/web/i18n/${_loc}.json")
endforeach()
string(JOIN ";" _engram_i18n_locales_arg ${ENGRAM_I18N_LOCALES})
get_target_property(_engram_serve_type engram_serve TYPE)
if(EXISTS "${CMAKE_SOURCE_DIR}/web/index.html" AND NOT _engram_serve_type STREQUAL "INTERFACE_LIBRARY")
  add_custom_command(
    OUTPUT "${WEB_UI_H}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_SOURCE_DIR}/web/index.html
      -DOUTPUT=${WEB_UI_H}
      -DSYMBOL=k_web_ui_html
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake
    DEPENDS
      "${CMAKE_SOURCE_DIR}/web/index.html"
      "${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake"
    COMMENT "Generating serve/web_ui.h from web/index.html"
    VERBATIM
  )
  add_custom_command(
    OUTPUT "${ADMIN_UI_H}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_SOURCE_DIR}/web/admin.html
      -DOUTPUT=${ADMIN_UI_H}
      -DSYMBOL=k_admin_ui_html
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake
    DEPENDS
      "${CMAKE_SOURCE_DIR}/web/admin.html"
      "${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake"
    COMMENT "Generating serve/admin_ui.h from web/admin.html"
    VERBATIM
  )
  add_custom_command(
    OUTPUT "${WEB_I18N_H}"
    COMMAND ${CMAKE_COMMAND}
      "-DI18N_LOCALES=${_engram_i18n_locales_arg}"
      -DI18N_DIR=${CMAKE_SOURCE_DIR}/web/i18n
      -DOUTPUT=${WEB_I18N_H}
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake
    DEPENDS
      ${_engram_i18n_inputs}
      "${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake"
    COMMENT "Generating serve/web_i18n.h from web/i18n/*.json"
    VERBATIM
  )
  target_sources(engram_serve PRIVATE "${WEB_UI_H}" "${ADMIN_UI_H}" "${WEB_I18N_H}")
  target_include_directories(engram_serve PRIVATE "${CMAKE_BINARY_DIR}/generated")
endif()

if(ENGRAM_ENABLE_CUDA)
  engram_static_library(engram_core_cuda
    src/core/arena.cpp
    src/core/dma_batch.cpp
    src/core/graph.cpp
    src/core/heap.cpp
    src/core/memory.cpp
    src/core/uploader.cpp
    src/core/vmm.cpp
  )
  engram_link(engram_core_cuda PUBLIC engram_core_host ${ENGRAM_CUDART})
  if(ENGRAM_HAS_SM120A_ENABLED)
    set(_engram_120_defs ENGRAM_HAS_SM120A=1)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
      list(APPEND _engram_120_defs ENGRAM_HAS_SM120F=1)
    else()
      foreach(_a IN LISTS _engram_120a_archs)
        list(APPEND _engram_120_defs ENGRAM_HAS_SM${_a}A_ARCH=1)
      endforeach()
    endif()
    get_target_property(_core_cuda_type engram_core_cuda TYPE)
    if(_core_cuda_type STREQUAL "INTERFACE_LIBRARY")
      target_compile_definitions(engram_core_cuda INTERFACE ${_engram_120_defs})
    else()
      target_compile_definitions(engram_core_cuda PUBLIC ${_engram_120_defs})
    endif()
  endif()

  engram_static_library(engram_kernels_common
    src/kernels/common/l2.cu
  )
  target_link_libraries(engram_kernels_common PUBLIC engram_core_cuda)

  engram_library(engram_kernels_blas src/kernels/blas)
  engram_link(engram_kernels_blas PUBLIC engram_core_cuda ${ENGRAM_CUBLASLT})

  engram_static_library(engram_kernels_dense
    src/kernels/dense/block_gemm_120a.cu
    src/kernels/dense/dequant.cu
    src/kernels/dense/embed.cu
    src/kernels/dense/exl3_dense.cu
    src/kernels/dense/fp8_a16.cu
    src/kernels/dense/gates.cu
    src/kernels/dense/gemv.cu
    src/kernels/dense/gemv_dp4a.cu
    src/kernels/dense/gemv_gated_mix.cu
    src/kernels/dense/gemv_native.cu
    src/kernels/dense/gemv_q8_quant.cu
    src/kernels/dense/gemv_silu.cu
    src/kernels/dense/gemv_swiglu.cu
    src/kernels/dense/gemv_topk.cu
    src/kernels/dense/grouped_proj.cu
    src/kernels/dense/mix.cu
    src/kernels/dense/mix_fused_l2.cu
    src/kernels/dense/mx_decode.cu
    src/kernels/dense/nvfp4_quant_120a.cu
    src/kernels/dense/q8_tc_gemm.cu
    src/kernels/dense/router.cu
    src/kernels/dense/rows.cu
    src/kernels/dense/s8tc.cu
    src/kernels/dense/s8tc_fused.cu
    src/kernels/dense/s8tc_repack.cu
    src/kernels/dense/s8tc_tiled.cu
    src/kernels/dense/s8tc_topk_stage1.cu
    src/kernels/dense/s8tc_topk_wide.cu
    src/kernels/dense/small_gemm.cu
    src/kernels/dense/w8a8_gemm.cu
  )
  engram_link(engram_kernels_dense PUBLIC engram_kernels_common engram_core_cuda)

  engram_library(engram_kernels_control src/kernels/control)
  engram_link(engram_kernels_control PUBLIC engram_kernels_common engram_core_cuda)

  engram_static_library(engram_kernels_moe
    src/kernels/moe/cache.cu
    src/kernels/moe/down.cu
    src/kernels/moe/down_120a.cu
    src/kernels/moe/down_kquant.cu
    src/kernels/moe/exl3_decode.cu
    src/kernels/moe/exl3_prefill.cu
    src/kernels/moe/iq_dp4a.cu
    src/kernels/moe/lora.cu
    src/kernels/moe/mxfp4_decode.cu
    src/kernels/moe/nvfp4_bf16tc.cu
    src/kernels/moe/nvfp4_bf16tc_120a.cu
    src/kernels/moe/repack.cu
    src/kernels/moe/route.cu
    src/kernels/moe/s8tc_down.cu
    src/kernels/moe/s8tc_nongated.cu
    src/kernels/moe/rtr.cu
    src/kernels/moe/s8tc_up.cu
    src/kernels/moe/spill_ring.cu
    src/kernels/moe/up.cu
    src/kernels/moe/up_120a.cu
    src/kernels/moe/up_kquant.cu
    src/kernels/moe/wgemm.cu
    src/kernels/moe/wgemm_120a.cu
    src/kernels/moe/wgemm_mxfp4_120a.cu
    src/kernels/moe/wgemm_mxfp8_120a.cu
    src/kernels/moe/wgemm_fp8.cu
    src/kernels/moe/wgemm_int8.cu
    src/kernels/moe/wgemm_q8.cu
  )
  engram_link(engram_kernels_moe PUBLIC engram_kernels_common engram_core_cuda)

  engram_static_library(engram_kernels_head
    src/kernels/head/bitmask.cu
    src/kernels/head/penalties.cu
    src/kernels/head/pruned_unembed.cu
    src/kernels/head/radix.cu
    src/kernels/head/select.cu
    src/kernels/head/slots.cu
    src/kernels/head/topk_lm_head.cu
  )
  target_link_libraries(engram_kernels_head PUBLIC engram_kernels_common engram_core_cuda)

  engram_static_library(engram_kernels_attn
    src/kernels/attn/decode_lb.cu
    src/kernels/attn/decode_m1.cu
    src/kernels/attn/decode_paged.cu
    src/kernels/attn/decode_seal.cu
    src/kernels/attn/decode_seal_low.cu
    src/kernels/attn/decode_tc.cu
    src/kernels/attn/dispatch.cpp
    src/kernels/attn/gqa_decode.cu
    src/kernels/attn/gqa_decode_paged.cu
    src/kernels/attn/gqa_decode_tc.cu
    src/kernels/attn/gqa_pack.cu
    src/kernels/attn/gqa_pack_paged.cu
    src/kernels/attn/gqa_prefill.cu
    src/kernels/attn/gqa_prefill_seal.cu
    src/kernels/attn/gqa_prefill_sparse.cu
    src/kernels/attn/gqa_prefill_sparse_120a.cu
    src/kernels/attn/mla_decode.cu
    src/kernels/attn/mla_pack.cu
    src/kernels/attn/mla_prefill.cu
    src/kernels/attn/pack_paged.cu
    src/kernels/attn/prefill.cu
    src/kernels/attn/prefill_lb.cu
    src/kernels/attn/prefill_seal.cu
    src/kernels/attn/qsa_append.cu
    src/kernels/attn/qsa_score.cu
    src/kernels/attn/qsa_select.cu
    src/kernels/attn/qsa_select_120a.cu
    src/kernels/attn/seal_pack.cu
    src/kernels/attn/sparse_indexer.cu
  )
  target_link_libraries(engram_kernels_attn PUBLIC engram_kernels_common engram_core_cuda)

  engram_static_library(engram_kernels_norm
    src/kernels/norm/mhc.cu
    src/kernels/norm/norm.cu
  )
  target_link_libraries(engram_kernels_norm PUBLIC engram_kernels_common engram_core_cuda)

  engram_static_library(engram_kernels_rope
    src/kernels/rope/rope.cu
  )
  target_link_libraries(engram_kernels_rope PUBLIC engram_kernels_common engram_core_cuda)

  engram_static_library(engram_kernels_gdn
    src/kernels/gdn/conv1d.cu
    src/kernels/gdn/norm_gated.cu
    src/kernels/gdn/prefill.cu
    src/kernels/gdn/recurrent.cu
    src/kernels/gdn/slots.cu
    src/kernels/gdn/slots_commit.cu
  )
  target_link_libraries(engram_kernels_gdn PUBLIC engram_kernels_common engram_core_cuda)

  engram_static_library(engram_lora
    src/lora/fold.cu
  )
  target_link_libraries(engram_lora PUBLIC
    engram_lora_host
    engram_kernels_blas
    engram_kernels_common
    engram_core_cuda
  )

  engram_static_library(engram_nn
    src/nn/attn.cpp
    src/nn/embedding.cpp
    src/nn/head.cpp
    src/nn/linear.cpp
    src/nn/mla.cpp
    src/nn/mlp.cpp
    src/nn/moe.cpp
    src/nn/norm.cpp
  )
  target_link_libraries(engram_nn PUBLIC
    engram_kernels_norm
    engram_kernels_rope
    engram_kernels_dense
    engram_kernels_blas
    engram_kernels_attn
    engram_kernels_moe
    engram_kernels_head
    engram_core_cuda
  )

  engram_static_library(engram_edit
    src/edit/upload.cpp
  )
  engram_link(engram_edit PUBLIC engram_edit_host engram_core_cuda)

  engram_static_library(engram_gpu_cuda
    src/gpu/cluster_probe.cu
    src/gpu/device.cpp
    src/gpu/vram.cpp
  )
  engram_link(engram_gpu_cuda PUBLIC engram_gpu_host engram_core_cuda)
  engram_link(engram_gpu_cuda PRIVATE engram_kernels_common)

  engram_static_library(engram_models_common
    src/models/common/dflash2/forward.cpp
    src/models/common/dflash2/graph.cpp
    src/models/common/dflash2/load.cpp
    src/models/common/dflash2/slots.cpp
    src/models/common/dflash2/kernels/attn.cu
    src/models/common/dflash2/kernels/gemv.cu
    src/models/common/dflash2/kernels/q4_topk.cu
    src/models/common/dflash2/kernels/select_walk.cu
    src/models/common/dflash2/kernels/select_tree.cu
    src/models/common/elastic_vmm.cpp
    src/models/common/exl3_load.cpp
    src/models/common/expert_tier.cpp
    src/models/common/hybrid/kernels/ops.cu
    src/models/common/logprob_capture.cpp
    src/models/common/sampler.cpp
    src/models/common/stage.cpp
    src/models/common/spec/make.cpp
    src/models/common/spec/mtp_pool.cpp
    src/models/common/spec/suffix_drafter.cpp
    src/models/common/spill/forward.cpp
    src/models/common/vision/host.cpp
    src/models/common/vision/vit_merger.cpp
    src/models/common/vision/kernels/vit_merger.cu
  )
  target_compile_definitions(engram_models_common PUBLIC ENGRAM_HAS_CUDA=1)
  target_link_libraries(engram_models_common PUBLIC
    engram_models_common_host
    engram_gpu_cuda
    engram_edit
    engram_nn
  )

  engram_static_library(engram_model_inkling2
    src/models/inkling2/batch.cpp
    src/models/inkling2/dspark/forward.cpp
    src/models/inkling2/dspark/load.cpp
    src/models/inkling2/forward.cpp
    src/models/inkling2/inkling2.cpp
    src/models/inkling2/load.cpp
    src/models/inkling2/spec.cpp
    src/models/inkling2/state.cpp
    src/models/inkling2/vision.cpp
    src/models/inkling2/kernels/draft/attention.cu
    src/models/inkling2/kernels/draft/block.cu
    src/models/inkling2/kernels/draft/fold.cu
    src/models/inkling2/kernels/draft/markov.cu
    src/models/inkling2/kernels/vision/vision.cu
  )
  target_link_libraries(engram_model_inkling2 PUBLIC
    engram_model_inkling2_host
    engram_models_common
    engram_models_registry_host
    engram_kernels_control
    engram_lora
  )

  set(DRAFT_SHORTLIST_INC "${CMAKE_BINARY_DIR}/generated/models/inkling2/shortlist.inc")
  add_custom_command(
    OUTPUT "${DRAFT_SHORTLIST_INC}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_SOURCE_DIR}/src/models/inkling2/shortlist.bin
      -DOUTPUT=${DRAFT_SHORTLIST_INC}
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateShortlist.cmake
    DEPENDS
      "${CMAKE_SOURCE_DIR}/src/models/inkling2/shortlist.bin"
      "${CMAKE_SOURCE_DIR}/cmake/GenerateShortlist.cmake"
    COMMENT "Generating shortlist.inc from shortlist.bin"
    VERBATIM
  )
  target_sources(engram_model_inkling2 PRIVATE "${DRAFT_SHORTLIST_INC}")
  target_include_directories(engram_model_inkling2 PRIVATE "${CMAKE_BINARY_DIR}/generated")

  engram_static_library(engram_tier_cuda
    src/tier/host_ram.cpp
    src/tier/make.cpp
  )
  engram_link(engram_tier_cuda PUBLIC engram_tier_host engram_core_cuda)

  engram_static_library(engram_model_qwen35
    src/models/qwen35/batch.cpp
    src/models/qwen35/forward.cpp
    src/models/qwen35/load.cpp
    src/models/qwen35/mtp/forward.cpp
    src/models/qwen35/mtp/load.cpp
    src/models/qwen35/mtp/slots.cpp
    src/models/qwen35/qwen35.cpp
    src/models/qwen35/state.cpp
  )
  target_link_libraries(engram_model_qwen35 PUBLIC
    engram_model_qwen35_host
    engram_models_common
    engram_models_registry_host
    engram_lora
    engram_kernels_gdn
    engram_kernels_control
  )

  engram_static_library(engram_model_qwen4
    src/models/qwen4/batch.cpp
    src/models/qwen4/state.cpp
    src/models/qwen4/forward.cpp
    src/models/qwen4/kernels/hc_cluster.cu
    src/models/qwen4/kernels/ops.cu
    src/models/qwen4/kernels/slots.cu
    src/models/qwen4/load.cpp
    src/models/qwen4/mtp/forward.cpp
    src/models/qwen4/mtp/load.cpp
    src/models/qwen4/mtp/slots.cpp
    src/models/qwen4/qwen4.cpp
    src/models/qwen4/spec.cpp
  )
  target_link_libraries(engram_model_qwen4 PUBLIC
    engram_model_qwen4_host
    engram_models_common
    engram_models_registry_host
    engram_lora
    engram_kernels_gdn
    engram_kernels_control
  )

  engram_static_library(engram_model_deepseek
    src/models/deepseek/deepseek.cpp
    src/models/deepseek/dspark/forward.cpp
    src/models/deepseek/dspark/load.cpp
    src/models/deepseek/engram.cpp
    src/models/deepseek/forward.cpp
    src/models/deepseek/load.cpp
    src/models/deepseek/state.cpp
    src/models/deepseek/vision.cpp
    src/models/deepseek/kernels/dspark.cu
    src/models/deepseek/kernels/engram.cu
    src/models/deepseek/kernels/vision.cu
  )
  target_link_libraries(engram_model_deepseek PUBLIC
    engram_model_deepseek_host
    engram_models_common
    engram_models_registry_host
    engram_lora
    engram_nn
    engram_image
  )
  target_link_libraries(engram_model_deepseek PRIVATE nlohmann_json::nlohmann_json)

  engram_static_library(engram_model_nemochonk
    src/models/nemochonk/batch.cpp
    src/models/nemochonk/decode.cpp
    src/models/nemochonk/load.cpp
    src/models/nemochonk/rtr_load.cpp
    src/models/nemochonk/mtp/forward.cpp
    src/models/nemochonk/mtp/load.cpp
    src/models/nemochonk/mtp/slots.cpp
    src/models/nemochonk/nemochonk.cpp
    src/models/nemochonk/prefill.cpp
    src/models/nemochonk/spec.cpp
    src/models/nemochonk/state.cpp
    src/models/nemochonk/vision.cpp
    src/models/nemochonk/kernels/gdp.cu
    src/models/nemochonk/kernels/gdp_wy.cu
    src/models/nemochonk/kernels/vision.cu
    src/models/nemochonk/kernels/wide_residual.cu
  )
  target_link_libraries(engram_model_nemochonk PUBLIC
    engram_model_nemochonk_host
    engram_models_common
    engram_models_registry_host
    engram_lora
    engram_kernels_gdn
    engram_kernels_control
    engram_image
  )
  target_link_libraries(engram_model_nemochonk PRIVATE nlohmann_json::nlohmann_json)

  engram_static_library(engram_model_muse_glimmer
    src/models/muse_glimmer/batch.cpp
    src/models/muse_glimmer/forward.cpp
    src/models/muse_glimmer/kernels/ops.cu
    src/models/muse_glimmer/load.cpp
    src/models/muse_glimmer/muse_glimmer.cpp
    src/models/muse_glimmer/spec.cpp
    src/models/muse_glimmer/state.cpp
    src/models/muse_glimmer/vision.cpp
  )
  target_link_libraries(engram_model_muse_glimmer PUBLIC
    engram_model_muse_glimmer_host
    engram_models_common
    engram_models_registry_host
    engram_lora
    engram_nn
    engram_image
  )

  engram_static_library(engram_engine_cuda
    src/engine/live.cpp
    src/engine/validate.cpp
  )
  engram_link(engram_engine_cuda PUBLIC
    engram_engine_host
    engram_edit
    engram_tier_cuda
    engram_gpu_cuda
    engram_models_common
    engram_model_inkling2
    engram_model_qwen35
    engram_model_qwen4
    engram_model_deepseek
    engram_model_nemochonk
    engram_model_muse_glimmer
  )

  if(ENGRAM_BUILD_CLI)
    add_executable(engram
      src/cli/args.cpp
      src/cli/banner.cpp
      src/cli/bench.cpp
      src/cli/bench_suite.cpp
      src/cli/doctor.cpp
      src/cli/history.cpp
      src/cli/hud.cpp
      src/cli/main.cpp
      src/cli/models_preset.cpp
      src/cli/opencode.cpp
      src/cli/plan.cpp
      src/cli/plan_core.cpp
      src/cli/ppl.cpp
      src/cli/ppl_eval.cpp
      src/cli/sampling_defaults.cpp
      src/cli/serve.cpp
      src/cli/serve_args.cpp
      src/cli/sfumato_ui.cpp
      src/cli/suffix_build.cpp
      src/cli/validate.cpp
      src/cli/warm.cpp
      src/cli/warmup.cpp
    )
    target_include_directories(engram PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
    target_link_libraries(engram PRIVATE
      engram_serve
      engram_text
      engram_image
      engram_engine_cuda
    )
    if(WIN32)
      target_sources(engram PRIVATE src/cli/engram.manifest)
      target_link_libraries(engram PRIVATE ws2_32)
    elseif(UNIX AND NOT APPLE)
      set_target_properties(engram PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN"
      )
    endif()
    if(ENGRAM_STATIC_CUDA AND UNIX)
      target_link_options(engram PRIVATE -static-libstdc++ -static-libgcc)
    endif()
    engram_apply_warnings(engram)
    install(TARGETS engram RUNTIME DESTINATION bin)
  endif()
endif()

install(FILES LICENSE THIRD_PARTY_NOTICES.txt DESTINATION .)

if(ENGRAM_BUILD_TESTS)
  enable_testing()

  add_custom_target(engram_cpu_tests)

  add_library(engram_test_support INTERFACE)
  target_include_directories(engram_test_support INTERFACE
    ${PROJECT_SOURCE_DIR}/tests/common
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
  )

  function(engram_add_test label name rel_src)
    set(_full_src "${PROJECT_SOURCE_DIR}/${rel_src}")
    if(NOT EXISTS "${_full_src}")
      message(FATAL_ERROR "Missing test source: ${_full_src}")
    endif()
    add_executable(test_${name} "${_full_src}")
    target_link_libraries(test_${name} PRIVATE engram_test_support ${ARGN})
    engram_apply_warnings(test_${name})
    if(label STREQUAL "l0" AND NOT MSVC)
      target_compile_options(test_${name} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>"
      )
    endif()
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES LABELS "${label}" SKIP_RETURN_CODE 77)
    if(label STREQUAL "cpu")
      set_tests_properties(${name} PROPERTIES TIMEOUT 60)
      add_dependencies(engram_cpu_tests test_${name})
    elseif(label STREQUAL "l0")
      set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu TIMEOUT 120)
    elseif(label STREQUAL "l1")
      set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
    endif()
  endfunction()

  engram_add_test(cpu core_parse_math tests/cpu/core/parse_math.cpp engram_core_host)
  engram_add_test(cpu core_safetensors tests/cpu/core/safetensors.cpp engram_core_host)
  engram_add_test(cpu core_gguf tests/cpu/core/gguf.cpp engram_core_host)
  engram_add_test(cpu core_pack_v3 tests/cpu/core/pack_v3.cpp engram_core_host)
  engram_add_test(cpu core_checkpoint_multipart tests/cpu/core/checkpoint_multipart.cpp
                  engram_models_registry_host engram_models_common_host engram_text engram_core_host)
  engram_add_test(cpu core_load_plan_cpu tests/cpu/core/load_plan.cpp engram_core_host)
  engram_add_test(cpu core_layout_pack tests/cpu/core/layout_pack.cpp engram_core_host)
  engram_add_test(cpu core_os_memory tests/cpu/core/os_memory.cpp engram_core_host)
  engram_add_test(cpu core_os_net tests/cpu/core/os_net.cpp engram_core_host)
  engram_add_test(cpu core_url tests/cpu/core/url.cpp engram_serve engram_models_common_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu weights_policy tests/cpu/weights/policy.cpp engram_weights)
  engram_add_test(cpu gpu_profile tests/cpu/gpu/profile.cpp engram_gpu_host)
  engram_add_test(cpu gpu_memory_plan tests/cpu/gpu/memory_plan.cpp engram_gpu_host engram_engine_host engram_models_common_host engram_models_registry_host engram_model_qwen4_host engram_model_qwen35_host engram_model_nemochonk_host engram_model_deepseek_host engram_model_inkling2_host engram_text nlohmann_json::nlohmann_json)
  target_sources(test_gpu_memory_plan PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/args.cpp" "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp")
  if(ENGRAM_ENABLE_CUDA)
    set(_engram_rm_models_common engram_models_common)
  else()
    set(_engram_rm_models_common engram_models_common_host)
  endif()
  engram_add_test(cpu release_matrix tests/cpu/gpu/release_matrix.cpp
    engram_gpu_host engram_engine_host ${_engram_rm_models_common}
    engram_models_registry_host engram_model_qwen4_host engram_model_qwen35_host
    engram_model_nemochonk_host engram_model_deepseek_host engram_model_inkling2_host
    engram_text nlohmann_json::nlohmann_json)
  engram_add_test(cpu expert_tier_policy tests/cpu/models/expert_tier_policy.cpp engram_models_common_host engram_core_host)
  engram_add_test(cpu spill_moe_host tests/cpu/models/spill_moe_host.cpp engram_models_common_host engram_core_host)
  engram_add_test(cpu kv_math tests/cpu/weights/kv_math.cpp engram_gpu_host)
  engram_add_test(cpu tier_host tests/cpu/tier/host.cpp engram_tier_host)
  engram_add_test(cpu draft_suffix tests/cpu/spec/suffix.cpp engram_models_common_host engram_core_host nlohmann_json::nlohmann_json)
  target_sources(test_draft_suffix PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/history.cpp")
  engram_add_test(cpu disk_tier tests/cpu/tier/disk.cpp engram_tier_host)
  engram_add_test(cpu edit_parser tests/cpu/weights/edit_parser.cpp engram_edit_host)
  engram_add_test(cpu model_name_map tests/cpu/models/name_map.cpp engram_model_inkling2_host)
  engram_add_test(cpu model_inkling2_gguf tests/cpu/models/inkling2_gguf.cpp engram_model_inkling2_host engram_models_registry_host engram_models_common_host)
  engram_add_test(cpu model_nvfp4_reorder tests/cpu/models/nvfp4_reorder.cpp engram_models_common_host)
  engram_add_test(cpu qcache tests/cpu/models/qcache.cpp engram_model_inkling2_host engram_models_common_host)
  engram_add_test(cpu models_registry tests/cpu/models/registry.cpp engram_models_registry_host engram_models_common_host engram_model_deepseek_host)
  engram_add_test(cpu models_exl3_helpers tests/cpu/models/exl3.cpp engram_models_registry_host engram_models_common_host engram_gpu_host)
  engram_add_test(cpu models_lora tests/cpu/models/lora.cpp engram_lora_host)
  engram_add_test(cpu models_qwen35 tests/cpu/models/qwen35.cpp engram_model_qwen35_host engram_models_registry_host engram_models_common_host engram_gpu_host)
  engram_add_test(cpu models_qwen4 tests/cpu/models/qwen4.cpp engram_model_qwen4_host engram_models_registry_host engram_models_common_host engram_gpu_host)
  engram_add_test(cpu models_qwen4_ple tests/cpu/models/qwen4_ple.cpp engram_model_qwen4_host engram_models_common_host)
  engram_add_test(cpu models_nemochonk tests/cpu/models/nemochonk.cpp engram_model_nemochonk_host engram_models_registry_host engram_models_common_host engram_gpu_host engram_text engram_image nlohmann_json::nlohmann_json)
  engram_add_test(cpu models_muse_glimmer tests/cpu/models/muse_glimmer.cpp engram_model_muse_glimmer_host engram_models_registry_host engram_models_common_host engram_gpu_host engram_text nlohmann_json::nlohmann_json)
  engram_add_test(cpu models_deepseek_probe tests/cpu/models/deepseek_probe.cpp engram_model_deepseek_host engram_models_registry_host engram_models_common_host engram_gpu_host engram_text engram_image nlohmann_json::nlohmann_json)
  engram_add_test(cpu models_deepseek_engram tests/cpu/models/deepseek_engram.cpp engram_model_deepseek_host engram_models_common_host engram_text)
  engram_add_test(cpu models_logprob_capture tests/cpu/models/logprob_capture.cpp engram_models_common_host)
  if(ENGRAM_ENABLE_CUDA)
    engram_add_test(l0 models_logprob_capture_gpu tests/l0/models_logprob_capture_gpu.cpp engram_models_common engram_gpu_cuda)
  endif()
  if(ENGRAM_ENABLE_CUDA)
    engram_add_test(cpu models_dflash2 tests/cpu/models/dflash2.cpp engram_models_common)
    engram_add_test(cpu dispatch_matrix tests/cpu/nn/dispatch_matrix.cpp engram_nn)
    target_compile_definitions(test_dispatch_matrix PRIVATE ENGRAM_HAS_CUDA=1)
  else()
    engram_add_test(cpu models_dflash2 tests/cpu/models/dflash2.cpp engram_models_common_host)
    engram_add_test(cpu dispatch_matrix tests/cpu/nn/dispatch_matrix.cpp engram_gpu_host)
  endif()
  engram_add_test(cpu text_pyjson tests/cpu/text/pyjson.cpp engram_text)
  engram_add_test(cpu text_tokenizer tests/cpu/text/tokenizer.cpp engram_text engram_model_inkling2_host engram_model_deepseek_host)
  engram_add_test(cpu text_jinja_tokenizer_dos tests/cpu/text/jinja_tokenizer_dos.cpp
                  engram_gpu_host engram_engine_host engram_models_registry_host engram_models_common_host
                  engram_model_qwen4_host engram_model_inkling2_host engram_serve engram_text engram_core_host
                  nlohmann_json::nlohmann_json)
  target_sources(test_text_jinja_tokenizer_dos PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/args.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/serve_args.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp"
  )
  engram_add_test(cpu text_tekken tests/cpu/text/tekken.cpp engram_text nlohmann_json::nlohmann_json)
  engram_add_test(cpu text_stream tests/cpu/text/stream.cpp engram_text engram_model_inkling2_host engram_model_qwen4_host engram_model_deepseek_host)
  engram_add_test(cpu text_stream_parser tests/cpu/text/stream_parser.cpp engram_serve engram_text nlohmann_json::nlohmann_json)
  engram_add_test(cpu text_tool_matrix tests/cpu/text/tool_matrix.cpp engram_text engram_model_nemochonk_host engram_model_qwen4_host engram_model_qwen35_host engram_model_deepseek_host engram_model_inkling2_host nlohmann_json::nlohmann_json)
  engram_add_test(cpu text_multiturn_chat_matrix tests/cpu/text/multiturn_chat_matrix.cpp engram_text engram_model_nemochonk_host engram_model_qwen4_host engram_model_qwen35_host engram_model_deepseek_host engram_model_inkling2_host nlohmann_json::nlohmann_json)
  engram_add_test(cpu text_grammar tests/cpu/text/grammar.cpp engram_text engram_model_inkling2_host engram_model_qwen4_host engram_model_deepseek_host engram_model_nemochonk_host nlohmann_json::nlohmann_json)
  engram_add_test(cpu image_decode tests/cpu/image/decode.cpp engram_image)
  engram_add_test(cpu image_bicubic_opencv tests/cpu/image/bicubic_opencv.cpp engram_image)
  engram_add_test(cpu engine_options tests/cpu/engine/options.cpp engram_engine_host engram_serve engram_model_qwen4_host engram_models_common_host engram_text nlohmann_json::nlohmann_json)
  target_sources(test_engine_options PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/args.cpp"
                 "${PROJECT_SOURCE_DIR}/src/cli/serve_args.cpp"
                 "${PROJECT_SOURCE_DIR}/src/cli/models_preset.cpp"
                 "${PROJECT_SOURCE_DIR}/src/cli/sampling_defaults.cpp"
                 "${PROJECT_SOURCE_DIR}/src/cli/warm.cpp" "${PROJECT_SOURCE_DIR}/src/cli/opencode.cpp")
  engram_add_test(cpu cli_sampling_defaults tests/cpu/cli/sampling_defaults.cpp engram_core_host nlohmann_json::nlohmann_json)
  target_sources(test_cli_sampling_defaults PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/sampling_defaults.cpp")
  engram_add_test(cpu engine_scheduler tests/cpu/engine/scheduler.cpp engram_engine_host)
  engram_add_test(cpu engine_loop tests/cpu/engine/loop.cpp engram_engine_host)
  engram_add_test(cpu elastic_vmm_invariants tests/cpu/models/elastic_vmm_invariants.cpp
                  engram_gpu_host engram_engine_host engram_models_common_host engram_tier_host)
  engram_add_test(cpu planner_properties tests/cpu/gpu/planner_properties.cpp
                  engram_gpu_host engram_engine_host engram_models_common_host
                  engram_models_registry_host engram_model_qwen4_host engram_model_qwen35_host
                  engram_model_nemochonk_host engram_model_deepseek_host engram_model_inkling2_host
                  engram_text nlohmann_json::nlohmann_json)
  engram_add_test(cpu mixed_prefill_decode_fairness tests/cpu/engine/mixed_prefill_decode_fairness.cpp
                  engram_serve engram_engine_host engram_models_common_host engram_model_qwen4_host
                  httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu kv_reuse_3tier_fuzz tests/cpu/engine/kv_reuse_3tier_fuzz.cpp
                  engram_engine_host engram_models_common_host engram_tier_host)
  engram_add_test(cpu vision_matrix_and_edges tests/cpu/image/vision_matrix_and_edges.cpp
                  engram_serve engram_image engram_engine_host engram_models_common_host
                  engram_model_qwen4_host engram_model_nemochonk_host engram_model_deepseek_host
                  httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu tool_parser_fuzz tests/cpu/text/tool_parser_fuzz.cpp
                  engram_text engram_models_common_host engram_model_inkling2_host
                  engram_model_qwen35_host engram_model_qwen4_host engram_model_nemochonk_host
                  engram_model_deepseek_host nlohmann_json::nlohmann_json)
  engram_add_test(cpu edit_lora_steering_invariants tests/cpu/weights/edit_lora_steering_invariants.cpp
                  engram_serve engram_edit_host engram_lora_host engram_tier_host
                  engram_models_common_host engram_model_qwen4_host
                  httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu runtime_contracts tests/cpu/engine/runtime_contracts.cpp
                  engram_gpu_host engram_engine_host engram_models_common_host engram_model_qwen4_host engram_serve engram_tier_host nlohmann_json::nlohmann_json)
  target_sources(test_runtime_contracts PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/banner.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/sfumato_ui.cpp"
  )
  engram_add_test(cpu scheduler_fairness_invariants tests/cpu/engine/scheduler_fairness_invariants.cpp
                  engram_engine_host)
  engram_add_test(cpu grammar_async_spec_tsan tests/cpu/engine/grammar_async_spec_tsan.cpp
                  engram_engine_host engram_text engram_model_qwen4_host nlohmann_json::nlohmann_json)
  engram_add_test(cpu models_kv_pool tests/cpu/models/kv_pool.cpp engram_engine_host)
  engram_add_test(cpu spec_auto_budget tests/cpu/spec/auto_budget.cpp engram_models_common_host)
  engram_add_test(cpu spec_policy tests/cpu/spec/policy.cpp engram_models_common_host)
  engram_add_test(cpu tree_spec_host tests/cpu/spec/tree_spec.cpp engram_core_host)
  engram_add_test(cpu fastpath_contracts tests/cpu/engine/fastpath_contracts.cpp engram_engine_host engram_serve engram_models_common_host engram_model_inkling2_host engram_model_qwen35_host engram_model_qwen4_host engram_model_deepseek_host engram_text httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu engine_contracts tests/cpu/engine/contracts.cpp engram_models_common_host engram_core_host)
  target_sources(test_fastpath_contracts PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/args.cpp"
                 "${PROJECT_SOURCE_DIR}/src/cli/serve_args.cpp")
  engram_add_test(cpu core_log_json tests/cpu/core/log_json.cpp engram_core_host nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_stats_http tests/cpu/serve/stats_http.cpp engram_serve httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_openai_spec tests/cpu/serve/openai_spec.cpp engram_serve engram_models_common_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_http_torture tests/cpu/serve/http_torture.cpp engram_serve httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_opencode_and_admin_torture tests/cpu/serve/opencode_and_admin_torture.cpp engram_serve engram_model_qwen4_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_tool_matrix tests/cpu/serve/tool_matrix.cpp engram_serve engram_model_nemochonk_host engram_model_qwen4_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_multiturn_chat_matrix tests/cpu/serve/multiturn_chat_matrix.cpp engram_serve engram_model_nemochonk_host engram_model_qwen4_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_router tests/cpu/serve/router.cpp engram_serve engram_model_qwen4_host engram_model_inkling2_host)
  engram_add_test(cpu serve_async_sse tests/cpu/serve/async_sse.cpp engram_serve engram_model_qwen4_host engram_model_inkling2_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_metrics tests/cpu/serve/metrics.cpp engram_serve engram_model_qwen4_host engram_model_inkling2_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_admin tests/cpu/serve/admin.cpp engram_serve engram_model_qwen4_host engram_model_inkling2_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_stats_history tests/cpu/serve/stats_history.cpp engram_serve engram_models_common_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_trace tests/cpu/serve/trace.cpp engram_serve nlohmann_json::nlohmann_json)
  engram_add_test(cpu serve_i18n tests/cpu/serve/i18n.cpp engram_serve nlohmann_json::nlohmann_json)
  target_include_directories(test_serve_i18n PRIVATE "${CMAKE_BINARY_DIR}/generated")
  engram_add_test(cpu concurrency tests/cpu/engine/concurrency.cpp engram_serve engram_tier_host engram_models_common_host engram_model_inkling2_host engram_model_qwen4_host engram_model_deepseek_host httplib::httplib nlohmann_json::nlohmann_json)
  engram_add_test(cpu quant_concurrency tests/cpu/weights/quant_concurrency.cpp engram_models_common_host)
  engram_add_test(cpu stack_headroom tests/cpu/core/stack_headroom.cpp engram_serve engram_engine_host engram_model_inkling2_host engram_model_qwen4_host engram_model_deepseek_host engram_models_common_host engram_text nlohmann_json::nlohmann_json)
  target_sources(test_stack_headroom PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/args.cpp"
                 "${PROJECT_SOURCE_DIR}/src/cli/serve_args.cpp")
  engram_add_test(cpu fuzz_corpus_replay tests/fuzz/fuzz_corpus_replay.cpp engram_serve engram_text engram_core_host httplib::httplib nlohmann_json::nlohmann_json)
  target_compile_definitions(test_fuzz_corpus_replay PRIVATE ENGRAM_FUZZ_CORPUS_DIR="${PROJECT_SOURCE_DIR}/tests/fuzz/corpus")
  engram_add_test(cpu bench_suite tests/cpu/cli/bench_suite.cpp engram_engine_host engram_text nlohmann_json::nlohmann_json)
  target_sources(test_bench_suite PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/bench_suite.cpp")
  engram_add_test(cpu cli_ppl tests/cpu/cli/ppl.cpp engram_core_host nlohmann_json::nlohmann_json)
  engram_add_test(cpu cli_banner tests/cpu/cli/banner.cpp engram_gpu_host engram_engine_host engram_models_common_host engram_model_qwen4_host engram_model_inkling2_host engram_text nlohmann_json::nlohmann_json)
  target_sources(test_cli_banner PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/args.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/banner.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/sfumato_ui.cpp"
  )
  engram_add_test(cpu cli_hud tests/cpu/cli/hud.cpp engram_core_host engram_serve)
  target_sources(test_cli_hud PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/sfumato_ui.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/banner.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/hud.cpp"
  )
  target_sources(test_cli_ppl PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/ppl_eval.cpp")

  set_tests_properties(text_multiturn_chat_matrix PROPERTIES TIMEOUT 180)

  set_tests_properties(
    core_os_net
    core_url
    core_log_json
    concurrency
    quant_concurrency
    text_stream_parser
    text_multiturn_chat_matrix
    core_load_plan_cpu
    core_os_memory
    gpu_memory_plan
    planner_properties
    expert_tier_policy
    spill_moe_host
    serve_stats_http
    serve_openai_spec
    serve_http_torture
    serve_opencode_and_admin_torture
    serve_tool_matrix
    serve_multiturn_chat_matrix
    serve_router
    serve_async_sse
    serve_metrics
    serve_admin
    serve_stats_history
    serve_trace
    models_qwen35
    models_qwen4
    models_qwen4_ple
    models_nemochonk
    models_muse_glimmer
    models_deepseek_engram
    models_dflash2
    dispatch_matrix
    disk_tier
    draft_suffix
    spec_auto_budget
    spec_policy
    engine_options
    engine_scheduler
    engine_loop
    elastic_vmm_invariants
    mixed_prefill_decode_fairness
    kv_reuse_3tier_fuzz
    edit_lora_steering_invariants
    runtime_contracts
    scheduler_fairness_invariants
    grammar_async_spec_tsan
    models_kv_pool
    fastpath_contracts
    text_tokenizer
    text_tekken
    PROPERTIES LABELS "cpu;mt"
  )

  add_executable(bench_tokenizer tools/bench_tokenizer.cpp)
  target_include_directories(bench_tokenizer PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
  )
  target_link_libraries(bench_tokenizer PRIVATE engram_text nlohmann_json::nlohmann_json)
  engram_apply_warnings(bench_tokenizer)

  if(ENGRAM_ENABLE_CUDA)
    if(NOT WIN32)
      add_executable(vram_balloon tools/vram_balloon.cu)
      target_link_libraries(vram_balloon PRIVATE ${ENGRAM_CUDART})
      engram_apply_warnings(vram_balloon)
    endif()

    engram_add_test(cpu core_cuda_memory tests/cpu/core/cuda_memory.cpp engram_core_cuda)
    engram_add_test(l0 core_load_plan_gpu tests/l0/core_load_plan.cpp engram_core_cuda engram_gpu_cuda)
    engram_add_test(cpu tier_auto_pin_note tests/cpu/tier/auto_pin_note.cpp engram_tier_cuda)
    engram_add_test(cpu nn_ctx tests/cpu/nn/ctx.cpp engram_nn)
    set_tests_properties(nn_ctx PROPERTIES LABELS "cpu;mt")
    engram_add_test(cpu nn_ctx_exactness_invariants tests/cpu/nn/ctx_exactness_invariants.cpp engram_nn)
    set_tests_properties(nn_ctx_exactness_invariants PROPERTIES LABELS "cpu;mt")
    engram_add_test(l0 tier_disk_pinned tests/l0/tier_disk_pinned.cpp engram_tier_cuda)
    engram_add_test(l0 core_dma_batch tests/l0/core_dma_batch.cpp engram_core_cuda engram_kernels_blas engram_gpu_cuda)
    engram_add_test(l0 models_expert_tier tests/l0/models_expert_tier.cpp engram_models_common engram_gpu_cuda)
    engram_add_test(l0 models_hybrid_qkv_prep tests/l0/models_hybrid_qkv_prep.cpp engram_models_common engram_gpu_cuda)
    engram_add_test(l0 models_vision_streamer tests/l0/models_vision_streamer.cpp engram_models_common engram_kernels_blas engram_gpu_cuda)
    engram_add_test(l0 models_spill_moe tests/l0/models_spill_moe.cpp engram_models_common engram_nn engram_gpu_cuda)
    engram_add_test(l0 vmm_ram_park tests/l0/vmm_ram_park.cpp engram_core_cuda)
    engram_add_test(l0 vmm_elastic_kv tests/l0/vmm_elastic_kv.cpp engram_tier_cuda engram_gpu_cuda)
    engram_add_test(l0 vmm_elastic_roundtrip tests/l0/vmm_elastic_roundtrip.cpp engram_models_common engram_model_inkling2 engram_kernels_attn engram_kernels_rope engram_gpu_cuda)
    engram_add_test(l0 batch_invariance tests/l0/batch_invariance.cpp engram_nn engram_lora engram_kernels_dense engram_kernels_attn engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 qwen35_state_and_mtp_batch tests/l0/qwen35_state_and_mtp_batch.cpp engram_model_qwen35 engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 draft_suffix_and_ckpt tests/l0/draft_suffix_and_ckpt.cpp engram_models_common engram_gpu_cuda)
    engram_add_test(l0 prefill_scratch_exactness tests/l0/prefill_scratch_exactness.cpp engram_nn engram_gpu_cuda)
    engram_add_test(l0 nn_primitives tests/l0/nn_primitives.cpp engram_models_common engram_gpu_cuda)
    engram_add_test(l0 models_lora_fold tests/l0/models_lora_fold.cpp engram_lora engram_gpu_cuda)
    engram_add_test(l0 kernels_dense_gemv tests/l0/kernels_dense_gemv.cpp engram_nn engram_kernels_dense engram_kernels_blas engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 kernels_q8_tc_gemm tests/l0/kernels_q8_tc_gemm.cpp engram_nn engram_kernels_dense engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 kernels_qwen4_sh9_and_hc tests/l0/kernels_qwen4_sh9_and_hc.cpp engram_model_qwen4 engram_nn engram_kernels_dense engram_kernels_moe engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 kernels_qwen4_ple tests/l0/kernels_qwen4_ple.cpp engram_model_qwen4 engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 qwen4_mtp_batch tests/l0/qwen4_mtp_batch.cpp engram_model_qwen4 engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 qwen4_q8_batch tests/l0/qwen4_q8_batch.cpp engram_model_qwen4 engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 mtp_slot_pool tests/l0/mtp_slot_pool.cpp engram_models_common engram_gpu_cuda)
    engram_add_test(l0 kernels_fp8_a16_and_hc_cluster tests/l0/kernels_fp8_a16_and_hc_cluster.cpp engram_model_qwen4 engram_kernels_dense engram_kernels_blas engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 kernels_quant_matrix tests/l0/kernels_quant_matrix.cpp engram_nn engram_kernels_dense engram_kernels_moe engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 kernels_moe_experts tests/l0/kernels_moe_experts.cpp engram_nn engram_kernels_moe engram_gpu_cuda engram_models_common_host)
    if(ENGRAM_HAS_SM120A_ENABLED)
      add_library(test_nvfp4_mma_probe_120a OBJECT tests/l0/nvfp4_mma_probe_120a.cu)
      target_include_directories(test_nvfp4_mma_probe_120a PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
      )
      engram_configure_120a_target(test_nvfp4_mma_probe_120a)
      target_link_libraries(test_nvfp4_mma_probe_120a PRIVATE engram_core_cuda)
      target_sources(test_kernels_moe_experts PRIVATE $<TARGET_OBJECTS:test_nvfp4_mma_probe_120a>)
    endif()
    engram_add_test(l0 kernels_moe_lora tests/l0/kernels_moe_lora.cpp engram_nn engram_kernels_moe engram_gpu_cuda)
    engram_add_test(l0 kernels_moe_cache tests/l0/kernels_moe_cache.cpp engram_kernels_moe engram_gpu_cuda)
    engram_add_test(l0 kernels_attn_decode tests/l0/kernels_attn_decode.cpp engram_kernels_attn engram_gpu_cuda)
    engram_add_test(l0 kernels_attn_lb tests/l0/kernels_attn_lb.cpp engram_kernels_attn engram_gpu_cuda)
    engram_add_test(l0 kernels_attn_seal tests/l0/kernels_attn_seal.cpp engram_kernels_attn engram_gpu_cuda)
    target_sources(test_kernels_attn_seal PRIVATE tests/l0/seal_b2_l0.cu)
    engram_add_test(l0 kernels_attn_prefill tests/l0/kernels_attn_prefill.cpp engram_kernels_attn engram_gpu_cuda)
    engram_add_test(l0 kernels_gqa_qsa tests/l0/kernels_gqa_qsa.cpp engram_kernels_attn engram_gpu_cuda)
    engram_add_test(l0 kernels_paged_attn tests/l0/kernels_paged_attn.cpp engram_kernels_attn engram_kernels_gdn engram_gpu_cuda)
    engram_add_test(l0 kernels_head_sample tests/l0/kernels_head_sample.cpp engram_models_common engram_kernels_head engram_gpu_cuda)
    engram_add_test(l0 kernels_pruned_unembed tests/l0/kernels_pruned_unembed.cpp engram_kernels_head engram_kernels_dense engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 kernels_pdl_graph tests/l0/kernels_pdl_graph.cpp engram_kernels_norm engram_kernels_dense engram_kernels_moe engram_kernels_gdn engram_kernels_head engram_gpu_cuda)
    engram_add_test(l0 kernels_fuzz tests/l0/kernels_fuzz.cpp engram_kernels_dense engram_kernels_blas engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 dflash2_kernels tests/l0/dflash2_kernels.cpp engram_models_common engram_gpu_cuda)
    engram_add_test(l0 kernels_draft_block tests/l0/kernels_draft_block.cpp engram_model_inkling2 engram_gpu_cuda)
    engram_add_test(l0 kernels_vision_vit tests/l0/kernels_vision_vit.cpp engram_model_inkling2 engram_gpu_cuda)
    engram_add_test(l0 kernels_qwen4_vision tests/l0/kernels_qwen4_vision.cpp engram_model_qwen4 engram_gpu_cuda)
    engram_add_test(l0 qwen4_deferred_gdn_tree_and_slot_lifecycle tests/l0/qwen4_deferred_gdn_tree_and_slot_lifecycle.cpp engram_kernels_gdn engram_gpu_cuda)
    engram_add_test(l0 qwen4_step_graph_key_and_mapped_fallback tests/l0/qwen4_step_graph_key_and_mapped_fallback.cpp engram_model_qwen4 engram_gpu_cuda)
    engram_add_test(l0 kernels_bitlock tests/l0/kernels_bitlock.cpp engram_kernels_dense engram_kernels_moe engram_kernels_attn engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 residency_and_graph_parity tests/l0/residency_and_graph_parity.cpp engram_nn engram_tier_cuda engram_gpu_cuda)
    engram_add_test(l0 kernels_gdn tests/l0/kernels_gdn.cpp engram_kernels_gdn engram_gpu_cuda)
    engram_add_test(l0 kernels_exl3 tests/l0/kernels_exl3.cpp engram_kernels_dense engram_kernels_moe engram_model_qwen4 engram_gpu_cuda)
    engram_add_test(l0 kernels_moe_mxfp4 tests/l0/kernels_moe_mxfp4.cpp engram_kernels_moe engram_nn engram_gpu_cuda)
    engram_add_test(l0 kernels_moe_spill_ring tests/l0/kernels_moe_spill_ring.cpp engram_kernels_moe engram_nn engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 kernels_moe_rtr tests/l0/kernels_moe_rtr.cpp engram_kernels_moe engram_nn engram_gpu_cuda engram_weights)
    engram_add_test(l0 kernels_moe_iq_dp4a tests/l0/kernels_moe_iq_dp4a.cpp engram_kernels_moe engram_nn engram_gpu_cuda engram_weights)
    engram_add_test(l0 kernels_dense_router_fused tests/l0/kernels_dense_router_fused.cpp engram_kernels_dense engram_kernels_moe engram_gpu_cuda)
    engram_add_test(l0 kernels_q8_fusion_and_pruned tests/l0/kernels_q8_fusion_and_pruned.cpp engram_kernels_blas engram_kernels_dense engram_kernels_head engram_kernels_norm engram_nn engram_gpu_cuda)
    engram_add_test(l0 kernels_mhc tests/l0/kernels_mhc.cpp engram_kernels_norm engram_gpu_cuda)
    engram_add_test(l0 kernels_mla_dual_branch tests/l0/kernels_mla_dual_branch.cpp engram_kernels_attn engram_kernels_rope engram_kernels_dense engram_nn engram_gpu_cuda)
    engram_add_test(l0 kernels_deepseek_engram_vision tests/l0/kernels_deepseek_engram_vision.cpp engram_model_deepseek engram_kernels_moe engram_gpu_cuda)
    engram_add_test(l0 kernels_deepseek_dspark tests/l0/kernels_deepseek_dspark.cpp engram_model_deepseek engram_kernels_head engram_gpu_cuda)
    engram_add_test(l0 kernels_nemochonk_gdp tests/l0/kernels_nemochonk_gdp.cpp engram_model_nemochonk engram_kernels_attn engram_kernels_head engram_gpu_cuda)
    engram_add_test(l0 kernels_nemochonk_vision tests/l0/kernels_nemochonk_vision.cpp engram_model_nemochonk engram_gpu_cuda)
    engram_add_test(l0 nemochonk_step_graph_and_mtp_rollback tests/l0/nemochonk_step_graph_and_mtp_rollback.cpp engram_model_nemochonk engram_gpu_cuda)
    engram_add_test(l0 kernels_muse_glimmer tests/l0/kernels_muse_glimmer.cpp engram_model_muse_glimmer engram_kernels_norm engram_kernels_head engram_gpu_cuda)
    engram_add_test(l0 kernels_muse_glimmer_vision tests/l0/kernels_muse_glimmer_vision.cpp engram_model_muse_glimmer engram_gpu_cuda nlohmann_json::nlohmann_json)
    engram_add_test(l0 muse_glimmer_step_graph_and_swa_lifecycle tests/l0/muse_glimmer_step_graph_and_swa_lifecycle.cpp engram_model_muse_glimmer engram_gpu_cuda nlohmann_json::nlohmann_json)
    engram_add_test(l0 kv_all12_matrix tests/l0/kv_all12_matrix.cpp engram_kernels_attn engram_gpu_cuda)
    engram_add_test(l0 quant_all_loaders tests/l0/quant_all_loaders.cpp engram_nn engram_kernels_dense engram_kernels_moe engram_gpu_cuda engram_models_common_host)
    engram_add_test(l0 lora_quant_and_steering tests/l0/lora_quant_and_steering.cpp engram_lora engram_edit engram_nn engram_kernels_dense engram_model_deepseek engram_gpu_cuda engram_models_common_host)

    set_tests_properties(
      kv_all12_matrix
      quant_all_loaders
      lora_quant_and_steering
      residency_and_graph_parity
      core_load_plan_gpu
      nn_primitives
      models_lora_fold
      models_logprob_capture_gpu
      tier_disk_pinned
      vmm_elastic_kv
      vmm_elastic_roundtrip
      batch_invariance
      qwen35_state_and_mtp_batch
      draft_suffix_and_ckpt
      prefill_scratch_exactness
      core_dma_batch
      models_expert_tier
      models_spill_moe
      kernels_moe_cache
      kernels_quant_matrix
      kernels_pdl_graph
      dflash2_kernels
      kernels_vision_vit
      kernels_draft_block
      kernels_mhc
      kernels_mla_dual_branch
      kernels_deepseek_engram_vision
      kernels_deepseek_dspark
      kernels_nemochonk_gdp
      kernels_nemochonk_vision
      nemochonk_step_graph_and_mtp_rollback
      kernels_muse_glimmer
      kernels_muse_glimmer_vision
      muse_glimmer_step_graph_and_swa_lifecycle
      kernels_gqa_qsa
      models_hybrid_qkv_prep
      models_vision_streamer
      kernels_fp8_a16_and_hc_cluster
      kernels_paged_attn
      kernels_moe_mxfp4
      kernels_moe_spill_ring
      kernels_moe_iq_dp4a
      kernels_moe_rtr
      kernels_dense_router_fused
      kernels_q8_fusion_and_pruned
      kernels_q8_tc_gemm
      kernels_qwen4_sh9_and_hc
      qwen4_mtp_batch
      qwen4_q8_batch
      mtp_slot_pool
      kernels_moe_experts
      kernels_dense_gemv
      kernels_attn_seal
      kernels_head_sample
      kernels_pruned_unembed
      kernels_bitlock
      PROPERTIES LABELS "l0;sanitizer_fast"
    )

    engram_add_test(l1 model_contract tests/l1/model_contract.cpp engram_engine_cuda)
    engram_add_test(l1 model_contract_deepseek tests/l1/model_contract_deepseek.cpp engram_engine_cuda nlohmann_json::nlohmann_json)
    engram_add_test(l1 model_contract_nemochonk tests/l1/model_contract_nemochonk.cpp engram_engine_cuda nlohmann_json::nlohmann_json)
    engram_add_test(l1 model_contract_muse_glimmer tests/l1/model_contract_muse_glimmer.cpp engram_engine_cuda nlohmann_json::nlohmann_json)
    engram_add_test(l1 model_layer tests/l1/model_layer.cpp engram_engine_cuda)
    engram_add_test(l1 model_reuse tests/l1/model_reuse.cpp engram_engine_cuda)
    engram_add_test(l1 model_decode_graph tests/l1/model_decode_graph.cpp engram_engine_cuda)
    engram_add_test(l1 model_prefill tests/l1/model_prefill.cpp engram_engine_cuda)
    engram_add_test(l1 model_prefill_batch tests/l1/model_prefill_batch.cpp engram_engine_cuda)
    engram_add_test(l1 model_drafter tests/l1/model_drafter.cpp engram_engine_cuda)
    engram_add_test(l1 model_vision tests/l1/model_vision.cpp engram_engine_cuda engram_image)
    engram_add_test(l1 model_router_hotswap tests/l1/model_router_hotswap.cpp engram_serve engram_engine_cuda)
    engram_add_test(l1 serve_admin_gpu tests/l1/serve_admin_gpu.cpp engram_serve engram_engine_cuda httplib::httplib nlohmann_json::nlohmann_json)
  endif()
endif()
