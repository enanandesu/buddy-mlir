set(BUDDY_LITE_MONO_DIR "" CACHE PATH "Local Lite-Mono sources and checkpoints")
set(BUDDY_LITE_MONO_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH "Python with Lite-Mono dependencies")
set(BUDDY_LITE_MONO_RISCV_CXX "" CACHE FILEPATH "Optional RISC-V Linux cross compiler")

if(NOT TARGET BuddyMLIRPythonModules)
  message(FATAL_ERROR "Lite-Mono requires BUDDY_MLIR_ENABLE_PYTHON_PACKAGES=ON")
endif()

set(model "${BUDDY_LITE_MONO_DIR}/Lite-Mono")
if(NOT EXISTS "${model}/networks/depth_encoder.py"
   OR NOT EXISTS "${BUDDY_LITE_MONO_DIR}/encoder.pth"
   OR NOT EXISTS "${BUDDY_LITE_MONO_DIR}/depth.pth")
  message(FATAL_ERROR "Set BUDDY_LITE_MONO_DIR as described in examples/BuddyLiteMono/README.md")
endif()

set(src "${CMAKE_CURRENT_SOURCE_DIR}")
set(out "${CMAKE_CURRENT_BINARY_DIR}")
set(python ${CMAKE_COMMAND} -E env
    "PYTHONPATH=${BUDDY_MLIR_PYTHON_PACKAGES_DIR}:$ENV{PYTHONPATH}"
    "${BUDDY_LITE_MONO_PYTHON}" -B)

# The package target orders the import after synchronization. Depend on the
# synchronized files as well so changes to the importer regenerate the graph.
get_directory_property(frontend_files DIRECTORY "${BUDDY_SOURCE_DIR}/frontend/Python"
                       DEFINITION PYTHON_OUTPUT_FILES)
add_custom_command(
  OUTPUT forward.mlir subgraph0.mlir params.bin manifest.json lite-mono-config.h
  COMMAND ${python} "${src}/import_lite_mono.py" --model-dir "${BUDDY_LITE_MONO_DIR}"
          --output-dir "${out}"
  DEPENDS ${BUDDY_PYTHON_IMPORT_DEPENDS} python-package-buddy ${frontend_files}
          "${src}/import_lite_mono.py" "${src}/lite_mono.py"
          "${model}/networks/depth_encoder.py" "${model}/networks/depth_decoder.py"
          "${model}/layers.py" "${BUDDY_LITE_MONO_DIR}/encoder.pth"
          "${BUDDY_LITE_MONO_DIR}/depth.pth"
  VERBATIM)

# Keep activations outside the reduction loops of their consumers.
# Convert strided copies before lowering so the target needs no MLIR runtime.
configure_file(schedule.mlir schedule.mlir COPYONLY)
string(CONCAT graph_pipeline
  "builtin.module(transform-preload-library{transform-library-paths=schedule.mlir},"
  "func.func(tosa-to-linalg-named{prefer-conv2d-kernel-layout-hwcf},"
  "tosa-to-arith,tosa-to-linalg,tosa-to-tensor),convert-elementwise-to-linalg,"
  "canonicalize,cse,"
  "one-shot-bufferize{bufferize-function-boundaries},buffer-deallocation-pipeline,"
  "canonicalize,cse,func.func(optimize-allocation-liveness,convert-strided-memref-copy-to-linalg),"
  "transform-interpreter{entry-point=kernels},canonicalize,cse,"
  "convert-linalg-to-loops,lower-affine,canonicalize,cse,"
  "transform-interpreter{entry-point=contract},math-uplift-to-fma,"
  "convert-scf-to-cf,convert-cf-to-llvm,expand-strided-metadata,lower-affine,"
  "func.func(llvm-request-c-wrappers),convert-arith-to-llvm,convert-math-to-llvm,"
  "convert-math-to-libm,convert-func-to-llvm,finalize-memref-to-llvm,"
  "reconcile-unrealized-casts)")

add_custom_command(
  OUTPUT forward.ll subgraph0.ll
  BYPRODUCTS forward.llvm.mlir subgraph0.llvm.mlir
  COMMAND buddy-opt forward.mlir -llvm-request-c-wrappers -expand-strided-metadata
          -lower-affine -convert-arith-to-llvm -finalize-memref-to-llvm
          -convert-func-to-llvm -reconcile-unrealized-casts -o forward.llvm.mlir
  COMMAND buddy-opt subgraph0.mlir "-pass-pipeline=${graph_pipeline}" -o subgraph0.llvm.mlir
  COMMAND ${LLVM_TOOLS_BINARY_DIR}/mlir-translate -mlir-to-llvmir forward.llvm.mlir -o forward.ll
  COMMAND ${LLVM_TOOLS_BINARY_DIR}/mlir-translate -mlir-to-llvmir subgraph0.llvm.mlir -o subgraph0.ll
  DEPENDS buddy-opt forward.mlir subgraph0.mlir "${out}/schedule.mlir"
  VERBATIM)

function(lite_mono_objects arch)
  foreach(unit forward subgraph0)
    add_custom_command(
      OUTPUT ${unit}.${arch}.o
      BYPRODUCTS ${unit}.${arch}.bc
      COMMAND ${LLVM_TOOLS_BINARY_DIR}/opt "-passes=default<O3>" ${ARGN}
              ${unit}.ll -o ${unit}.${arch}.bc
      COMMAND ${LLVM_TOOLS_BINARY_DIR}/llc -O3 -filetype=obj -relocation-model=pic
              ${ARGN} ${unit}.${arch}.bc -o ${unit}.${arch}.o
      DEPENDS ${unit}.ll
      VERBATIM)
  endforeach()
endfunction()

lite_mono_objects(host -mcpu=native)
add_executable(buddy-lite-mono-run buddy-lite-mono-main.cpp lite-mono-config.h forward.host.o subgraph0.host.o)
target_include_directories(buddy-lite-mono-run PRIVATE "${out}")

function(lite_mono_test name)
  add_test(NAME example.buddy-lite-mono-${name}
    COMMAND ${python} "${src}/verify.py" --model-dir "${BUDDY_LITE_MONO_DIR}"
            --artifacts "${out}" --runner $<TARGET_FILE:buddy-lite-mono-run> ${ARGN})
  set_tests_properties(example.buddy-lite-mono-${name} PROPERTIES LABELS "example" TIMEOUT 300)
endfunction()

lite_mono_test(run)
lite_mono_test(landscape --image "${src}/../BuddyMobileNetV3/images/dog.png")
lite_mono_test(portrait --image "${src}/../images/gil_sample.png")

if(BUDDY_LITE_MONO_RISCV_CXX)
  include("${BUDDY_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_rvv_vlen.cmake")
  buddy_rvv_vlen_llc_attrs(rvv_attrs LLC_ATTRS "-mattr=+m,+a,+f,+d,+c,+v"
    VLEN "${BUDDY_RISCV_VLEN}" CONTEXT Lite-Mono)
  separate_arguments(rvv_attrs NATIVE_COMMAND "${rvv_attrs}")
  if(BUDDY_RISCV_VLEN)
    set(vlen_check "${BUDDY_SOURCE_DIR}/runtime/rvv/BuddyRvvVlen.c")
    set(vlen_flags "-DBUDDY_RVV_VLEN=${BUDDY_RISCV_VLEN}" "${vlen_check}")
  endif()
  # Keep the output-channel loop available for RVV vectorization.
  lite_mono_objects(rv64 -mtriple=riscv64-unknown-linux-gnu ${rvv_attrs}
    -target-abi=lp64d -unroll-max-count=4 -unroll-full-max-count=4)
  set(includes ${MLIR_INCLUDE_DIRS})
  list(TRANSFORM includes PREPEND "-I")
  add_custom_command(
    OUTPUT buddy-lite-mono-run-rv64
    COMMAND "${BUDDY_LITE_MONO_RISCV_CXX}" -std=c++17 -O3 -static -march=rv64gcv -mabi=lp64d
            ${includes} "-I${out}" "${src}/buddy-lite-mono-main.cpp" ${vlen_flags}
            forward.rv64.o subgraph0.rv64.o -o buddy-lite-mono-run-rv64
    DEPENDS "${src}/buddy-lite-mono-main.cpp" ${vlen_check}
            lite-mono-config.h forward.rv64.o subgraph0.rv64.o
    VERBATIM)
  add_custom_target(buddy-lite-mono-rv64 DEPENDS "${out}/buddy-lite-mono-run-rv64")
endif()
