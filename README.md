# Adreno Compute Engine (ACE)

**A Vulkan Compute library for Linux systems using Qualcomm Adreno GPUs.**

> **Project status: P1–P7 and P9–P12 validated; P8 register2x16 temporary default, physical validation and repeatability benchmark pending — v0.1.0**
>
> The synchronous and asynchronous public APIs, buffer-copy operations, batched dispatch, and baseline kernels have passed physical Joyeuse Adreno 618 validation with Mesa Turnip 26.1.6. P12 asynchronous submissions retain descriptor snapshots and referenced resources until GPU completion. P8 tiled matmul testing found 16x16 to be the leading variant across 256², 512², and 1024² workloads. The 16-wide tiled matmul selector now defaults to the register2x16 implementation as a temporary candidate; the original tiled-16 shader remains available for comparison. The final default decision awaits physical Adreno 618 validation of the register2x16 candidate and the repeatability benchmark campaign.

## Hardware device selection

ACE ranks supported devices by hardware class (discrete, integrated, then virtual), prefers compute-only queue families, and excludes CPU/software implementations. Vendor/model names are not hardcoded as preferred devices; Adreno is only a minor tie-breaker within the same class.

## 1. Project overview

Adreno Compute Engine (ACE) is a C++17 library that provides a reusable abstraction for general-purpose GPU computing through Vulkan.

The first development target is the following environment:

| Item | Target |
|---|---|
| Device | Xiaomi Redmi Note 9 Pro (Joyeuse) |
| SoC | Qualcomm Snapdragon 720G (SM7125) |
| GPU | Qualcomm Adreno 618 |
| Operating system | postmarketOS / Alpine Linux |
| Vulkan implementation | Mesa Turnip (Freedreno) |
| Compute API | Vulkan Compute |
| Language | C++17 |
| Build system | CMake |
| Shader format | SPIR-V |
| Shader source | GLSL compute shaders |

The library should remain usable on other Vulkan-capable GPUs. Adreno 618 is the first optimization target, not a hard-coded runtime requirement.

### 1.1 Main goal

Provide a practical C++ interface for:

- Discovering and initializing a Vulkan compute device.
- Creating GPU buffers and transferring data.
- Loading SPIR-V compute shaders.
- Dispatching compute workloads.
- Synchronizing CPU and GPU work safely.
- Measuring GPU execution and end-to-end latency.
- Reusing common compute kernels across applications.

The first deliverable is a reliable compute foundation. Performance tuning follows correctness, validation, and measurement.

### 1.2 Design principles

1. **Correctness first:** every kernel must have a CPU reference or another trustworthy validation path.
2. **Portable core:** use standard Vulkan functionality before adding vendor-specific paths.
3. **Explicit resource ownership:** Vulkan handles and memory must have clear lifetimes.
4. **Measurable performance:** separate GPU execution time from CPU submission and transfer time.
5. **Incremental optimization:** preserve a correct baseline kernel before introducing tuned variants.
6. **No hidden fallback:** report clearly which physical device performed the work.
7. **Small dependency set:** avoid large frameworks until a concrete need is demonstrated.

## 2. Scope and non-goals

### 2.1 In scope

- Vulkan compute device discovery and capability reporting.
- Compute queues, command pools, command buffers, and synchronization.
- Storage buffers and staging transfers.
- SPIR-V shader loading and compute pipeline creation.
- Descriptor sets and push constants.
- Buffer barriers and compute-to-host visibility.
- GPU timestamp profiling when supported.
- Basic kernels: vector addition, copy, reduction, and matrix multiplication.
- Tests, examples, and reproducible benchmarks.
- Adreno 618-specific tuning based on measured results.

### 2.2 Not in the initial scope

- Vulkan graphics, window systems, or display rendering.
- A CUDA-compatible API or CUDA implementation.
- An OpenCL backend.
- Android application integration.
- Neural-network graph execution or a complete inference runtime.
- Automatic shader compilation at runtime.
- Qualcomm proprietary SDK requirements.
- Kernel/driver modifications or a requirement for /dev/kgsl-3d0.
- A promise that every workload will be faster on the GPU than on the CPU.

AI inference, camera processing, image processing, and scientific computing are potential consumers of ACE. They are not part of the first runtime milestone.

## 3. Target platform and runtime requirements

### 3.1 Initial platform

Development and validation will prioritize postmarketOS on the Joyeuse device, using the system Vulkan loader and Mesa Turnip driver.

The implementation must discover devices through Vulkan. It must not assume:

- A fixed DRM render-node number.
- A fixed Vulkan physical-device index.
- A particular memory-type index.
- A particular queue-family index.
- That optional Vulkan features are available.
- That the Vulkan loader version equals the physical device API version.

The device name, vendor/device identifiers, API version, driver information, queue capabilities, memory properties, and relevant compute limits must be queried at runtime.

### 3.2 Build-time dependencies

The P1 build environment on the current Joyeuse target has been inspected. The required build components are already installed:

- GCC/G++ 15.2.0 or another C++17 compiler.
- CMake 4.2.3 and Ninja 1.9.
- `vulkan-headers` and `vulkan-loader-dev`.
- Runtime `vulkan-loader` and `mesa-vulkan-freedreno` (Mesa Turnip).
- OpenSSL `libcrypto` development files (`libssl-dev` on Debian/Ubuntu, `openssl-dev` on Alpine). Benchmarks hash build inputs and artifacts with the OpenSSL EVP API.

`glslangValidator` is required to compile the vector-add GLSL shader into Vulkan 1.1 SPIR-V during the build. `glslc` and SPIR-V Tools are optional. Vulkan validation layers were not detected in the target report and remain optional.

### 3.3 Vulkan version policy

The initial implementation should use a conservative Vulkan baseline and query actual device capabilities.

- **Baseline:** Vulkan 1.1-compatible compute functionality.
- **Optional path:** Vulkan 1.2/1.3 features only after checking device support.
- Do not make synchronization2, timeline semaphores, descriptor indexing, or other optional features mandatory for the first MVP.
- Prefer ordinary queue submission and fence-based completion initially.
- Add newer synchronization paths behind capability checks after the baseline is stable.

The loader's supported instance version and the physical device's supported API version are separate values and must be reported separately.

## 4. High-level architecture

    +------------------------------------------------------+
    |                  Applications                        |
    |       AI / Camera / Image / Scientific / Tools        |
    +---------------------------+--------------------------+
                                |
                                v
    +------------------------------------------------------+
    |                ACE Public C++ API                    |
    |   Engine | Buffer | Kernel | Dispatch | Profiler     |
    +---------------------------+--------------------------+
                                |
                                v
    +------------------------------------------------------+
    |                  ACE Core                            |
    | Device selection | Capabilities | Error handling     |
    | Resource lifetime | Validation | Configuration       |
    +---------------------------+--------------------------+
                                |
                                v
    +------------------------------------------------------+
    |               Vulkan Compute Backend                 |
    | Buffers | Memory | Descriptors | Pipelines            |
    | Commands | Barriers | Queue submission | Fences       |
    +---------------------------+--------------------------+
                                |
                                v
    +------------------------------------------------------+
    |               Mesa Turnip / Vulkan                   |
    |                    Freedreno                         |
    +---------------------------+--------------------------+
                                |
                                v
    +------------------------------------------------------+
    |             Qualcomm Adreno GPU                      |
    |                    Adreno 618                        |
    +------------------------------------------------------+

### 4.1 Public API layer

The public API should hide repetitive Vulkan setup while preserving explicit control over important operations.

Responsibilities:

- Own and expose the engine/device context.
- Create and describe buffers.
- Load compiled compute kernels.
- Bind resources and dispatch work.
- Wait for submitted work.
- Query device capabilities and profiling results.
- Return actionable errors instead of silently ignoring failures.

The public API must not expose raw Vulkan handles as its primary interface. A limited advanced API may expose native handles later, with clear lifetime and synchronization rules.

### 4.2 Core layer

Responsibilities:

- Vulkan instance and physical-device discovery.
- Compute queue-family selection.
- Logical-device creation.
- Capability and limit reporting.
- Resource lifetime tracking.
- Consistent error/result types.
- Debug naming and validation integration where supported.

### 4.3 Vulkan backend

Responsibilities:

- Buffer and device-memory allocation.
- Host mapping and staging transfers.
- Descriptor-set layouts and descriptor allocation.
- Shader modules and compute pipelines.
- Command recording and submission.
- Pipeline barriers and memory visibility.
- Fence-based completion and optional timestamp queries.

Vulkan objects must be destroyed in dependency-safe order. The engine/device context must outlive resources created from it.

### 4.4 Kernel layer

Kernels are independent compute workloads. Each kernel defines:

- Its shader source and compiled SPIR-V artifact.
- Descriptor bindings and resource access.
- Push-constant layout, if used.
- Local workgroup dimensions.
- Dispatch-size requirements.
- Required synchronization and memory visibility.
- Input bounds and output correctness rules.

The first kernels should be intentionally simple. Optimized variants must be selectable and benchmarkable against a reference implementation.

## 5. Current source tree

    Adreno-compute-engine/
    ├── CMakeLists.txt
    ├── CMakePresets.json
    ├── README.md
    ├── include/ace/
    │   ├── version.hpp
    │   ├── error.hpp
    │   ├── vulkan_context.hpp
    │   ├── buffer.hpp
    │   ├── compute_pipeline.hpp
    │   ├── dispatch.hpp
    │   ├── engine.hpp
    │   └── profiler.hpp
    ├── internal/ace/
    │   ├── numerical_check.hpp
    │   └── test_status.hpp
    ├── src/
    │   ├── main.cpp
    │   ├── error.cpp
    │   ├── vulkan_context.cpp
    │   ├── buffer.cpp
    │   ├── compute_pipeline.cpp
    │   ├── engine.cpp
    │   └── profiler.cpp
    ├── shaders/
    │   ├── vector_add.comp
    │   ├── copy.comp
    │   ├── reduction.comp
    │   ├── matmul_naive.comp
    │   ├── matmul_tiled.comp
    │   ├── matmul_tiled_8.comp
    │   ├── matmul_tiled_32.comp
    │   ├── matmul_register2x16.comp
    │   └── experiments/
    │       └── matmul_unrolled_16.comp
    ├── tests/
    │   ├── buffer_roundtrip.cpp
    │   ├── vector_add.cpp
    │   ├── kernel_suite.cpp
    │   ├── numerical_checks.cpp
    │   ├── parallel_for_rows.cpp
    │   └── public_api.cpp
    ├── benchmarks/
    │   ├── vector_add_bench.cpp
    │   ├── async_dispatch_bench.cpp
    │   ├── kernel_bench.cpp
    │   ├── parallel_for_rows.hpp
    │   └── P8.md
    ├── examples/
    │   ├── vector_add.cpp
    │   └── consumer/
    ├── scripts/
    │   ├── ace-dev.sh
    │   └── collect-env.sh
    └── .github/workflows/
        └── cmake-build.yml

## 6. Core subsystem design

### 6.1 Engine and device selection

The engine initialization sequence is:

1. Create a Vulkan instance.
2. Enable debug utilities and validation only when available and requested.
3. Enumerate physical devices.
4. Query each device's properties, features, memory, and queue families.
5. Identify queue families that support compute operations.
6. Select a suitable device according to an explicit selection policy.
7. Query and enable only the required supported features.
8. Create the logical device and compute queue.
9. Initialize command and resource-management objects.
10. Expose a device-information report.

Default selection should prefer a suitable hardware GPU over a software implementation, but the selection policy must be visible and overrideable. The engine must print the selected device and driver so that a benchmark cannot silently run on an unexpected device.

A future explicit selection option may support device index, vendor/device identifier, or device name. An index is only meaningful for the current enumeration and must not be treated as a persistent device identity.

### 6.2 Capability report

At minimum, the diagnostic example should report:

- Physical-device name and type.
- Vendor ID and device ID.
- Device API version.
- Driver name/version when available.
- Queue-family index and timestamp-valid bits.
- Maximum compute workgroup dimensions and invocation count.
- Maximum storage-buffer range.
- Push-constant size limit.
- Relevant memory heaps and memory types.
- Enabled optional features.

The report should distinguish queried support from features actually enabled on the logical device.

### 6.3 Buffer and memory manager

The first memory implementation should prioritize correctness and transparency over aggressive suballocation.

Initial buffer roles:

- **Device-local storage:** frequently accessed by compute shaders.
- **Host-visible upload/staging:** CPU-to-GPU input.
- **Host-visible readback:** GPU-to-CPU output.
- **Uniform/storage metadata:** small parameter or structured-data buffers when needed.

Memory policy:

- Select memory types by required and preferred property flags.
- Prefer device-local memory for compute-heavy storage when available.
- Prefer host-coherent memory for simple mapped transfers when available.
- Support explicit flush/invalidate operations for non-coherent mapped memory.
- Align non-coherent ranges to nonCoherentAtomSize.
- Check allocation size, offset, and buffer-range limits.
- Keep buffer usage flags consistent with actual operations.
- Never assume host-visible device-local memory exists.

For the MVP, one Vulkan allocation per buffer is acceptable if it simplifies correctness. A suballocator or memory pool can be introduced after profiling demonstrates that allocation overhead is significant.

Buffer states and access transitions must be tracked sufficiently to produce correct barriers. The first API may use explicit transition or submission operations rather than attempting a fully automatic resource-state system.

### 6.4 Shader and pipeline management

The first version uses offline shader compilation:

    GLSL compute shader
           |
           | glslangValidator
           v
    SPIR-V (.spv)
           |
           | ACE runtime
           v
    VkShaderModule -> Descriptor Layout -> Pipeline Layout
           -> Compute Pipeline -> Dispatch

Rules:

- Runtime loads validated SPIR-V modules.
- Shader compilation is a build-time operation.
- Pipeline creation errors must include shader/module context.
- Descriptor binding numbers and types must match the shader.
- Push-constant ranges must match shader declarations and device limits.
- Local workgroup sizes must respect physical-device limits.
- Kernel dispatch dimensions must be checked before submission.
- Every kernel must guard against out-of-range global invocation IDs unless its dispatch contract guarantees exact coverage.

Pipeline caching may be added after the first working compute example. Persistent cache files must be invalidated or safely ignored when driver/device cache compatibility changes.

### 6.5 Command submission and synchronization

The MVP should use a straightforward submission model:

- One compute queue.
- A command pool owned by the backend.
- Command buffers recorded for explicit workloads.
- Fence-based completion.
- Explicit pipeline barriers for relevant producer/consumer transitions.
- Host waits only when the API requests completed results.

The design must distinguish:

- Execution ordering.
- Memory visibility.
- Host completion.
- Resource lifetime.

A fence signaling completion does not replace a required memory barrier. Likewise, a memory barrier does not mean the CPU may read a resource before GPU execution has completed.

Do not add multiple queues, asynchronous transfer queues, timeline semaphores, or a complex scheduler until a measured use case requires them.

### 6.6 Profiling and diagnostics

The profiler should offer two separate timing categories:

1. **GPU execution time:** Vulkan timestamp queries, only when supported by the selected queue/device.
2. **CPU/end-to-end time:** host-side wall-clock measurements around upload, submission, waiting, and readback.

GPU timestamp support must be checked using the queue family's timestamp-valid bits. Convert timestamp differences using the reported timestamp period and handle valid-bit wraparound correctly.

The benchmark output must label the timing method. Do not present CPU wall-clock time as GPU time or compare measurements with different scopes as if they were equivalent.

Diagnostics should include:

- Selected device and driver.
- Workload dimensions.
- Workgroup dimensions and dispatch count.
- Upload, execution, and readback timing where measurable.
- Warm-up count and measured iteration count.
- Average, median, minimum, and variability.
- Correctness/validation result.
- Relevant device limits and optional-feature status.

## 7. Public API direction

The following is an illustrative API direction only. It is not implemented and may change as the first runtime is built.

    #include <ace/ace.hpp>

    int main() {
        ace::Engine engine;

        // Initialization should return a structured result in the real API.
        auto status = engine.initialize();
        if (!status) {
            return 1;
        }

        const auto device = engine.deviceInfo();
        // Print device.name, device.apiVersion, and device.driverName.

        auto input = engine.createBuffer(/* size and usage */);
        auto output = engine.createBuffer(/* size and usage */);

        auto kernel = engine.loadKernel("shaders/vector_add.spv");

        // Upload input data, bind resources, and dispatch.
        // Exact method names and types will be finalized during implementation.

        engine.waitIdle();
        return 0;
    }

### 7.1 API requirements

- Initialization and resource creation must report errors.
- Buffer sizes and offsets use explicit byte units.
- Dispatch dimensions are explicit and validated.
- Upload/readback operations must define whether they are synchronous or asynchronous.
- Resource ownership must be RAII-based.
- A resource must not outlive its engine/device context.
- Destruction must not race with pending GPU work.
- The API must make synchronization requirements understandable.
- Raw Vulkan escape hatches, if added, must be clearly marked as advanced.

### 7.2 Error model

The public API should use a consistent result/error model rather than relying on unchecked exceptions or silent failure.

Errors should retain useful context, such as:

- Vulkan operation that failed.
- VkResult, when applicable.
- Resource or shader name.
- Requested size or dispatch dimensions.
- Device/driver context where relevant.

The precise Result<T> and error-code definitions will be finalized in the initial implementation milestone.

## 8. Initial kernel roadmap

| Kernel | Purpose | Priority |
|---|---|---:|
| Device information | Validate Vulkan device discovery | P0 |
| Vector addition | First end-to-end compute dispatch | P1 |
| Buffer copy | Validate transfer and memory visibility | P1 |
| Matrix multiplication baseline | Establish a correctness/performance reference | P2 |
| Tiled matrix multiplication | Explore workgroup/shared-memory optimization | P3 |
| Reduction | Test synchronization and parallel aggregation | P3 |
| Image operations | Add image-specific formats and workloads later | P4 |

### 8.1 Matrix multiplication strategy

Matrix multiplication is a benchmark workload, not the only purpose of ACE.

Implementation sequence:

1. Implement a simple, bounds-checked reference compute shader.
2. Validate output against a CPU reference.
3. Establish upload, dispatch, and readback timing separately.
4. Add a tiled shader variant.
5. Sweep supported workgroup sizes and tile shapes.
6. Measure register pressure, local/shared-memory use, and occupancy-related constraints where observable.
7. Keep the fastest validated variant for each supported workload range.
8. Record the device/driver configuration alongside results.

Do not assume that a larger tile, more dispatch rows, or a larger workgroup is always faster. Adreno 618 tuning must be based on measured results.

## 9. Benchmark methodology

The `ace-kernel-bench matmul-tiled-16` selector uses the register2x16 implementation as its temporary default. The printed `Kernel identity`, `Shader SPIR-V`, and `Selector note` lines state the resolved kernel, so raw output is never ambiguous about which shader ran. Use `matmul-tiled-16-baseline` (or the legacy `matmul-tiled` selector) to run the original 16x16 shader for comparison. This selection does not change the public ACE API. The register2x16 shader is built in standard configurations; `ACE_BUILD_OPT_EXPERIMENTS` continues to control separate exploratory variants such as loop unrolling. Physical Adreno 618 validation of the register2x16 candidate and the paired repeatability measurements are still pending; the existing benchmark data is not sufficient for a final default decision.

Benchmark results are meaningful only when the workload and timing boundaries are documented.

### 9.1 Required procedure

- Build with release optimization.
- Record the exact commit and build configuration.
- Record physical-device and driver information.
- Run warm-up iterations before measured iterations.
- Use the same input sizes and correctness checks for comparisons.
- Run multiple measured iterations.
- Report median and spread, not only the best result.
- Separate upload, GPU execution, and readback when possible.
- Record CPU thread count for CPU comparisons.
- Avoid comparing results collected under materially different thermal conditions.
- Re-run correctness validation after every kernel optimization.

### 9.2 Benchmark categories

- **Dispatch overhead:** small workload; measures fixed submission costs.
- **Compute throughput:** large enough workload to reduce fixed overhead.
- **Transfer bandwidth:** upload and readback measured independently.
- **End-to-end latency:** complete application-visible operation.
- **Scaling:** multiple workload sizes to identify crossover points.

### 9.3 Result format

    ACE benchmark
    Commit:
    Date:
    Device:
    GPU:
    Vulkan device API:
    Driver:
    Kernel:
    Input dimensions:
    Workgroup size:
    Dispatch dimensions:
    Warm-up iterations:
    Measured iterations:
    Upload time:
    GPU execution time:
    Readback time:
    End-to-end time:
    Correctness:
    Notes:

A CPU result is a useful comparison only when it performs the same operation with equivalent precision and validation.

## 10. Testing and correctness

Testing is required before performance claims.

### 10.1 Unit tests

Test host-side logic independently where practical:

- Dimension and byte-size calculations.
- Dispatch-size calculations.
- Alignment helpers.
- Capability selection.
- Error formatting.
- Benchmark statistics.

### 10.2 Vulkan integration tests

Run on a real Vulkan compute device:

- Instance and device initialization.
- Compute queue selection.
- Buffer creation and destruction.
- Upload and readback.
- Shader loading and pipeline creation.
- Vector-add dispatch.
- Buffer copy and visibility.
- Invalid shader and invalid dispatch error paths.
- Repeated create/dispatch/destroy cycles.

### 10.3 Kernel validation

For every kernel:

- Test minimum and non-multiple dimensions.
- Test dimensions larger than one workgroup.
- Test boundary and tail handling.
- Validate output against a CPU reference.
- Include tolerance rules for floating-point results.
- Test repeated dispatches and resource reuse.

Validation layers should be enabled during development when available. Their absence must be reported rather than treated as proof that the application is validation-clean.

## 11. Performance and Adreno-specific optimization policy

Adreno-specific optimization starts only after the portable baseline is correct.

Potential optimization areas:

- Workgroup-size and tile-size sweeps.
- Reducing dispatch count.
- Coalesced storage-buffer access.
- Avoiding unnecessary CPU/GPU transfers.
- Reusing buffers and pipelines.
- Reducing allocation and descriptor-update overhead.
- Appropriate vectorized data layouts.
- Shared/local memory use only when supported and beneficial.
- Pipeline cache reuse.
- Avoiding synchronization that is not required.

Every optimization must have:

1. A baseline result.
2. A correctness comparison.
3. A repeatable benchmark.
4. A clear record of the device and driver.
5. A measured benefit large enough to justify complexity.

Do not hard-code Adreno assumptions into generic core code. Device-specific variants should be selected through capability checks and benchmark evidence.

## 12. Development milestones

Milestones are ordered so each stage produces a testable result.

| Milestone | Deliverable | Acceptance criteria |
|---|---|---|
| P0 — Design | This architecture specification | Scope and interfaces reviewed |
| P1 — Bootstrap | CMake project, headless device-info, logical device and compute queue | Builds and reports the selected hardware Vulkan device on Joyeuse |
| P2 — Runtime hardening | Structured errors, reusable runtime components, validation/debug integration | Initialization, failure paths, and shutdown are tested |
| P3 — Memory | Buffers, mapping, upload, readback | Round-trip data test passes |
| P4 — Compute | SPIR-V loading, descriptors, pipeline, dispatch | Vector addition passes CPU validation |
| P5 — Synchronization | Barriers, fences, resource lifetime rules | Repeated dispatch/readback is correct |
| P6 — Profiler | Timestamp and host timing | Timing scopes are labeled and repeatable |
| P7 — Kernels | Copy, reduction, matrix multiplication | Correctness tests pass on Joyeuse / Adreno 618 |
| P8 — Tuning | Adreno 618 kernel variants | Improvements are benchmarked and documented |
| P9 — Reuse | Stable public API and example integration | External example uses ACE without backend internals |

A milestone is complete only when its acceptance criteria pass. Do not skip correctness tests to reach a benchmark milestone.

## 13. Build and run workflow

Use the Development preset for implementation and target validation:

    git pull --ff-only origin main
    ./scripts/ace-dev.sh check
    ./scripts/ace-dev.sh configure
    ./scripts/ace-dev.sh build
    ./scripts/ace-dev.sh test

Development uses Debug, requests Vulkan validation when the layer is installed, validates each generated SPIR-V module with `spirv-val`, and registers hardware tests with CTest. The helper refuses to build or run from a Release/Production cache. Run individual checks with `device-info`, `buffer-test`, `vector-add-test`, `kernel-test`, or `public-api`; use `benchmark` only after correctness tests pass.

Production is separate and is not used for development validation:

    cmake --preset production
    cmake --build --preset production --parallel 4

Run the headless device report:

    ./build/ace-device-info

For a strict Joyeuse target check (fail unless the selected GPU name contains Adreno 618):

    ./build/ace-device-info --require-adreno-618

For optional Vulkan validation (uses `VK_LAYER_KHRONOS_validation` when installed):

    ./build/ace-device-info --validation

To require the validation layer and fail clearly if it is unavailable:

    ./build/ace-device-info --require-validation

The debug-utils messenger is enabled automatically when `VK_EXT_debug_utils` is available. It prints Vulkan warning and error messages to standard error. Validation is opt-in; the normal device-info command does not require the validation layer.

The utility does not create a surface or use a display. It excludes CPU/software Vulkan devices, prefers Adreno 618 when present, and prints the actual selected physical device.

### 13.1 Physical Adreno 618 release gate

A release is not verified by host CI alone. GitHub-hosted runners have no Adreno GPU and CI configures `ACE_ENABLE_GPU_TESTS=OFF`, so CI only proves that the code and shaders compile and that CPU-only tests pass. Physical validation must run on the Joyeuse Adreno 618 with Mesa Turnip and must be recorded as a release gate:

    cmake -S . -B build/physical -G Ninja \
      -DCMAKE_BUILD_TYPE=Debug \
      -DACE_DEVELOPMENT_MODE=ON \
      -DACE_VALIDATE_SPIRV=ON \
      -DACE_ENABLE_GPU_TESTS=ON \
      -DACE_REQUIRE_CANDIDATE_COVERAGE=ON
    cmake --build build/physical --parallel 4
    ctest --test-dir build/physical --output-on-failure

- `ACE_ENABLE_GPU_TESTS=ON` registers the device, buffer, compute, public-API, and kernel-suite tests with CTest.
- `ACE_REQUIRE_CANDIDATE_COVERAGE=ON` makes every scheduled register2x16 candidate shape mandatory; the suite fails if a candidate fails, skips, or does not run.
- These tests must execute on real hardware. Do not report them as passing based on host CI, and do not treat a `ctest` run with `ACE_ENABLE_GPU_TESTS=OFF` as GPU coverage.
- The release gate requires a passing kernel suite on Adreno 618, including the register2x16 candidate shapes, plus the recorded device and driver output.

Before building or running on the target, verify that:

- The Vulkan loader is installed.
- The Mesa Turnip driver is discoverable by the loader.
- The selected physical device is Adreno 618, not a software device.
- The device exposes a compute-capable queue.
- Required SPIR-V files exist.
- The application can access the relevant DRM device through the active system configuration.

The first diagnostic executable should print device and driver information before any kernel benchmark is attempted.

### Campaign thermal sensor coverage

The benchmark campaign requires each of these thermal `type` names individually: `cpu0-thermal` through `cpu9-thermal`, `cpuss0-thermal`, `cpuss1-thermal`, `gpuss0-thermal`, `gpuss1-thermal`, `battery`, and `qcom_qg`. A missing, unreadable, invalid, or duplicate thermal-zone type aborts the campaign before or during measurement, including duplicate types that are not required but would otherwise be recorded. A single unknown, non-duplicate type does not affect required sensor coverage. CPU/GPU sensors retain the 65°C abort threshold; `battery` and `qcom_qg` retain the 60°C threshold. The campaign records readings for recognized sensors in its telemetry evidence.

Campaign interruption and failure handling: SIGINT/SIGTERM/SIGHUP are handled in normal control flow; the campaign terminates the benchmark process group, tracks the direct child's running/reaped state, and attempts to retain partial logs/CSV evidence if telemetry callbacks or disk writes fail. A setup cleanup that cannot collect child status reports an explicitly unreaped child instead of covering the failure. Finalization validates headers and row content, retries missing rows without duplicating them, and treats each artifact independently. The original exception is the primary CLI error; cleanup and finalization diagnostics are printed separately. Reaping is an OS operation: if the kernel persistently returns a non-`EINTR` `waitpid` error, userspace cannot guarantee reaping and reports the child as unreaped rather than claiming success.

Campaign wall-clock timeout (BUG-07): each benchmark process attempt has a 300 s default wall-clock limit, configurable with `--timeout-sec N` (positive integer; `0`, negative, and non-numeric values are rejected). The monitor checks `steady_clock` between bounded output reads: at most 1 MiB or 50 ms of child output per iteration, so a continuously writing child cannot starve the deadline check. On expiry the campaign sends SIGTERM, waits 100 ms, then SIGKILLs the benchmark process group, reaps the direct child with `waitpid(WNOHANG)` for at most 5 s, and drains the pipe for at most 2 s after the child exits. A child that is observed to exit at the deadline poll is treated as completed, not timed out. If the child output pipe cannot be made non-blocking, the attempt is terminated and reported as a failure instead of falling through to a potentially blocking read. Retained child output is capped at 16 MiB per attempt; excess bytes are still drained and discarded, and the log receives `[OUTPUT TRUNCATED after 16777216 bytes]`. Timeouts are recorded as exit status 143, `retry_reason`, the console `TIMEOUT:` line, and a `WALL-CLOCK TIMEOUT` raw-log marker; `ECHILD` or an unreapable child is reported as unreaped, never as success. A cleanup failure is reported separately on stderr and in the raw log (`CLEANUP ERROR:`); it does not replace the timeout, interrupt, or thermal exit status, nor the retry reason. Limits remain: `vkWaitForFences` uses `UINT64_MAX` and only the process deadline contains a GPU/driver hang; telemetry sysfs reads and CSV appends run on the monitoring thread, so a blocking sysfs or filesystem call can delay the deadline indefinitely; a descendant that escapes the process group (`setsid`) survives SIGKILL; post-run finalization writes are outside the per-process timeout. No global campaign budget is added.

Campaign build, provenance, device, and CV policy: the campaign executable itself requires a Release build with `ACE_DEVELOPMENT_MODE=OFF`; a Debug or Development binary exits before running any benchmark, and `ace-benchmark-campaign --build-info` prints the build type, mode, commit, and Release verdict. Every benchmark header must carry `Build mode`, `Build type`, `Commit`, `Device`, `Vendor ID`, `Device ID`, and `Device type`. The campaign rejects a missing, `unknown`, malformed, stale, or mismatched commit, a non-Production/Debug build, a software rasterizer, and any device that is not a hardware Qualcomm Adreno 618 (vendor `0x5143`, device `0x06010800`). Benchmark statistics print `cv` for humans and `cv_full` at full double precision for machine decisions; the campaign parses `cv_full`, rejects a `NOISE=HIGH` flag that disagrees with it, and keeps the 5% threshold. CSV `cv_percent` fields retain full precision; only the console display is rounded to two decimals.

Build identity: compute builds capture the full Git HEAD at configure time, fail if HEAD has moved before or during the build, and fail to publish the manifest if any build input changes while the build runs. The input scope is `CMakeLists.txt`, `CMakePresets.json`, `cmake/`, `benchmarks/`, `include/`, `internal/`, `src/`, and `shaders/`; `tests/`, `docs/`, and `benchmarks/results/` are not inputs. Tracked dirty and deleted paths and relevant untracked files are recorded with their content hashes, so a dirty tree is recorded rather than rejected, while the revision itself is never guessed. `build/ace-build-identity.json` additionally records SHA-256 digests of both benchmark executables and every SPIR-V artifact, and is itself digest-protected. `ace-kernel-bench` and `ace-benchmark-campaign` verify the manifest, their own bytes, the peer executable, and the SPIR-V files at startup and refuse to run on a mismatch; `--build-info` prints the identity fields. A source tree without Git history cannot be configured.

## 14. Repository workflow and coding conventions

- Use C++17 for the initial public API and implementation.
- Keep Vulkan-specific implementation in src/backend/vulkan/.
- Keep public headers under include/ace/.
- Keep shader source under shaders/.
- Use CMake targets instead of hard-coded compiler commands.
- Keep examples small and runnable.
- Make errors explicit; do not silently continue after Vulkan failures.
- Use RAII for Vulkan resources.
- Avoid premature abstraction and premature optimization.
- Keep benchmark output machine-readable in a later milestone.
- Every performance-related change should include before/after measurements.

Suggested commit sequence:

1. docs: define ACE architecture and development plan
2. build: add initial CMake project
3. feat: add Vulkan device discovery
4. feat: add buffer and transfer abstractions
5. feat: add compute pipeline and vector add
6. feat: add compute profiling
7. feat: add baseline matrix multiplication
8. perf: tune Adreno compute kernels

## 15. Risks and engineering constraints

| Risk | Mitigation |
|---|---|
| Driver feature differences | Query capabilities and use a conservative baseline |
| Non-coherent host memory | Implement aligned flush/invalidate handling |
| Incorrect barriers | Define producer/consumer access and validate with tests |
| GPU/CPU timing confusion | Report timing scopes separately |
| Thermal variation | Record conditions and use repeated measurements |
| Over-optimization | Preserve a portable reference implementation |
| Shader/device mismatch | Validate SPIR-V and report pipeline creation errors |
| Resource lifetime bugs | Use RAII and test repeated resource cycles |
| Unexpected software-device selection | Print and verify the selected physical device |

## 16. Definition of the first usable release

The first usable release is not an AI engine. It is a small, dependable Vulkan compute library.

A first release candidate must:

- Build on the target postmarketOS environment.
- Discover and identify the Adreno 618 through Vulkan.
- Create and destroy its Vulkan resources cleanly.
- Upload and read back a buffer correctly.
- Load a SPIR-V compute shader.
- Dispatch vector addition and validate the result.
- Report errors without silently falling back.
- Provide reproducible CPU and GPU timing information when supported.
- Include build instructions and a runnable example.

Only after these requirements pass should ACE expand into optimized matrix multiplication, image processing, or AI-oriented kernels.

## 17. Current status

- [x] Repository created and architecture documented.
- [x] P1 Vulkan bootstrap, device discovery, and strict Adreno 618 selection validated on Joyeuse.
- [x] P2 structured Vulkan errors, optional validation/debug-utils integration, and host CI build.
- [ ] P2 failure-path and validation-layer verification (validation layer unavailable on the target).
- [x] P3 RAII buffers, memory-type selection, mapped access, and non-coherent flush/invalidate implementation.
- [x] P3 host-visible buffer round-trip verified on Joyeuse / Adreno 618.
- [x] P3 staged GPU buffer-copy path, barriers, fence wait, and repeated round-trip verified on Joyeuse.
- [x] P3 non-coherent upload/readback and Buffer move/self-move checks passed on Joyeuse / Adreno 618.
- [x] P4 SPIR-V loader, storage descriptors, compute pipeline, push constants, and dispatch.
- [x] P4 device-local vector-add GPU test passed on Joyeuse / Adreno 618 (10,003 elements, three iterations, exact CPU-reference match).
- [x] P5 repeated dispatch/readback synchronization path verified by the vector-add test.
- [x] P6 GPU timestamp query and CPU submit/wait profiler implementation committed.
- [x] P6 vector-add benchmark harness with warm-up, repeated samples, and timing-scope labels committed.
- [x] P6 profiler and benchmark execution verified on Joyeuse / Adreno 618 (GPU timestamps available; 12 measured iterations).
- [x] P7 baseline copy, reduction, and naive matrix-multiplication shaders plus CPU-reference test harness committed.
- [x] P7 copy kernel passed on Joyeuse / Adreno 618 (10,003 uint32 elements, exact match).
- [x] P7 reduction kernel passed on Joyeuse / Adreno 618 (10,003 inputs, 157 partial sums, exact uint64 CPU total).
- [x] P7 naive FP32 matrix multiplication passed on Joyeuse / Adreno 618 (37x23 multiplied by 23x29; absolute/relative tolerance 1e-4).
- [x] P7 vector-add regression test passed after kernel-suite integration.
- [x] P8 copy/reduction/matmul benchmark harness with per-iteration CPU-reference validation; baseline measurements recorded on Joyeuse.
- [x] P8 tiled matmul 8x8/16x16/32x32 variants and CPU-reference tests, including non-multiple edge dimensions.
- [x] P8 physical Adreno 618 tile sweep at 256², 512², and 1024²; 16x16 led all three sizes and remains the measured baseline. Register2x16 is the temporary default candidate pending repeatability validation.
- [x] P8 larger tiled-matmul correctness and benchmark runs at 1536² and 1792² on Joyeuse; 16x16 remains the measured baseline.
- [ ] P8 broader workload/thermal repeatability sweep.
- [x] P9 reusable Engine/StorageBuffer/ComputeKernel API and installed ACE::Core CMake package.
- [x] P9 independent consumer compiles against the installed package in Development Debug and Production Release CI.
- [x] P9 public API runtime smoke test on Joyeuse / Adreno 618 (confirmed passing).

- [x] P10 synchronous GPU buffer-to-buffer copy API implemented and validated on Joyeuse; CI run #67 passed Development Debug and Production Release.
- [x] P11 batched compute dispatch implemented and validated on the physical Joyeuse / Adreno 618; CI run #78 passed Development Debug and Production Release.
- [x] P12 asynchronous submissions with retained descriptor snapshots and resource lifetimes validated on Joyeuse; the async benchmark reported 1.55x batch throughput over sequential dispatch for the tested workload.
- [x] P16-A verification gate hardening: CPU CI now runs both `ace-parallel-for-rows` and `ace-numerical-check`; the benchmark header prints the resolved kernel identity; the physical Adreno 618 release gate is documented.
- [ ] P13 public DeviceSummary capability fields and contract checks implemented; CI and physical Joyeuse runtime validation pending.

**Current phase: P8/P13 closure and the P16-A verification gate.**

P9 through P12 are implemented and have passed physical Joyeuse / Adreno 618 API validation. The P12 asynchronous benchmark measured a 1.55x batch-throughput improvement over sequential dispatch for the tested vector-add workload; this reflects submission/overlap behavior, not a 1.55x faster shader. P8 tile-size sweep results favor 16x16 over 8x8 and 32x32; larger 1536² and 1792² runs also passed the CPU-reference check. P13 exposes queried compute workgroup limits, invocation count, push-constant and storage-buffer limits, compute queue metadata, and timestamp-valid bits through DeviceSummary. CI validates compilation and package integration; the Development Debug job also runs the CPU-only numerical and parallel-row tests. CI configures `ACE_ENABLE_GPU_TESTS=OFF` and does not execute physical-GPU tests.

The P1–P7 baseline smoke tests and kernel correctness tests have target coverage on the Joyeuse Adreno 618. The P4 vector-add test exercises 10,003 elements with 64 invocations per workgroup, 157 workgroups, device-local storage buffers, staging transfers, and three exact CPU-reference-validated dispatch/readback rounds. P6 adds a two-query Vulkan timestamp interval around a caller-recorded command sequence, converts timestamp deltas using the device timestamp period, masks wraparound using the queue family's timestamp-valid bits, and reports CPU record/submit/fence-wait/query-retrieval time separately. If the queue does not expose timestamps, the profiler falls back to CPU timing and explicitly reports GPU timestamps as unavailable. The benchmark reports upload, GPU command interval, CPU submit/wait, readback, and end-to-end scopes with warm-up and measured iterations. CI compilation and Joyeuse runtime validation are tracked separately.

## P3 buffer and GPU-copy smoke test

Build the project on Joyeuse:

```sh
git pull --ff-only origin main
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
./scripts/ace-dev.sh build
```

Run the staged GPU buffer-copy test:

```sh
./build/ace-buffer-test
```

The test creates three buffers: host-visible upload, device-local storage, and host-visible readback. It copies 4096 `uint32_t` values through the GPU transfer path, reads them back, and validates three consecutive rounds. It also reports the selected memory types and host/device memory properties.

`Buffer::copyTo()` is synchronous in this milestone: it records a one-time command buffer, inserts the caller-declared source and destination buffer barriers, submits to the selected compute queue, and waits on a fence. Queue and command-pool operations are serialized per `VulkanContext`. The context must outlive its buffers. For later compute-to-transfer copies, pass the actual source stage/access; the default is intended for host-written source data.

The buffer regression test checks compatible memory types against each staging buffer's `memoryTypeBits`, size, and usage. It excludes `HOST_COHERENT` only when that specific buffer supports a usable host-visible non-coherent type; otherwise it reports the coherent fallback. Upload then exercises `vkFlushMappedMemoryRanges()`, and readback exercises `vkInvalidateMappedMemoryRanges()` after the GPU fence completes. The test reports both memory type indices, coherence flags, `nonCoherentAtomSize`, and offsets.

The same test covers Buffer move construction, move assignment, self-move assignment, and a host write/read round-trip after transfer. It also rejects a deterministic no-compatible-memory selection after buffer creation and proceeds with valid allocations to check that the context remains usable.

## P4 vector-add compute smoke test

The P4 target compiles `shaders/vector_add.comp` into Vulkan 1.1 SPIR-V with `glslangValidator` during the CMake build. The test uses host-visible upload/readback staging buffers and three device-local storage buffers, binds the storage buffers at descriptor bindings 0–2, pushes the element count, dispatches 64-thread workgroups, and verifies every `uint32_t` against a CPU reference. Its 10,003-element workload includes a partial final workgroup. Three upload/dispatch/readback iterations exercise repeated use of the pipeline and buffers.

Build requirements now include `glslangValidator` (Alpine package commonly provided by the `glslang` package):

```sh
git pull --ff-only origin main
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
./scripts/ace-dev.sh build
./build/ace-vector-add-test
```

This compute test exercises device-local storage memory and explicit staging transfers. The dispatch helper makes host and transfer writes visible to compute shaders, then makes shader writes visible to host reads and later transfers. The test must run on the real Adreno 618 target; host CI only compiles the code and shader.


## P6 GPU profiler and vector-add benchmark

The profiler records two Vulkan timestamp queries around a caller-provided command sequence when the selected compute queue reports nonzero `timestampValidBits`. Timestamp deltas are converted to nanoseconds using `timestampPeriod`, with wraparound masked to the valid bit width. When timestamp queries are unavailable, the profiler still reports CPU submission/wait time and marks GPU timing unavailable.

The vector-add benchmark uses device-local storage buffers with host-visible staging, three warm-up iterations, and twelve measured iterations. It reports average, median, minimum, and maximum for upload, GPU command interval, CPU submit + wait, readback, and end-to-end latency. The GPU interval includes the recorded barriers, pipeline/descriptor binding, and dispatch; it is not shader-instruction-only time. End-to-end includes upload, GPU execution, and readback, excluding CPU validation.

Build and run on Joyeuse:

```sh
git pull --ff-only origin main
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
./scripts/ace-dev.sh build
./build/ace-vector-add-test
./build/ace-vector-add-bench
```

The benchmark's correctness check runs on every iteration. Compare results only with the same element count, timing scope, driver, and thermal conditions.

## Environment diagnostic script

Before starting P1, collect the target device's actual build-toolchain, Vulkan runtime, shader compiler, ICD, queue-family, memory-property, and GPU-limit information.

After cloning the repository on the Joyeuse/postmarketOS device, run:

```sh
cd Adreno-compute-engine
sh scripts/collect-env.sh
```

The script is read-only: it does not install packages, change configuration, or make network requests. It creates a timestamped `ace-env-report-*.txt` file in the current directory. Review the report before sharing it. It intentionally avoids collecting usernames, hostnames, IP addresses, Wi-Fi credentials, or the kernel command line.

To choose a report filename:

```sh
sh scripts/collect-env.sh ace-env-report.txt
```


## P7 baseline compute kernel suite

The P7 baseline suite has passed on the physical Joyeuse Adreno 618 using Mesa Turnip 26.1.6. The output confirmed exact copy correctness, exact uint64 reduction total, and naive FP32 matrix multiplication within the declared absolute/relative tolerance. The existing vector-add regression test also passed after integration.

P7 adds three Vulkan 1.1-compatible compute shaders:

- `copy.comp`: bounds-checked uint32 storage-buffer copy, using 64 invocations per workgroup.
- `reduction.comp`: 64-element workgroup sum with shared-memory tree reduction; each workgroup writes one partial sum for CPU aggregation.
- `matmul_naive.comp`: bounds-checked row-major FP32 matrix multiplication with an 8x8 workgroup and no tiling optimization.

The `ace-kernel-test` executable runs all three kernels on device-local storage buffers with host-visible staging. It validates copy exactly, reduction against a uint64 CPU sum, and matrix multiplication against a CPU FP32 reference with absolute/relative tolerance. Non-multiple dimensions exercise shader tail guards.

Build and run on Joyeuse:

```sh
git pull --ff-only origin main
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
./scripts/ace-dev.sh build
./build/ace-kernel-test
```

P7 baseline correctness is validated on the real Adreno 618. CI compilation remains separate from target runtime validation. The naive matrix kernel is a correctness/performance baseline only; tiled variants and tuning belong to P8.


## P9 public C++ API and external consumer

`ace_core` now exports the installable CMake target `ACE::Core` and the `ACEConfig.cmake` package. Applications can include `ace/engine.hpp` without including Vulkan headers or managing Vulkan handles directly.

The public `ace::Engine` creates device-local storage buffers and SPIR-V compute kernels. `Engine::upload` and `Engine::download` manage staging buffers and synchronous transfers; `ComputeKernel::dispatch` uses the existing bounds-checked Vulkan backend. Resource wrappers retain shared engine state, keeping the Vulkan context alive until dependent buffers and kernels are destroyed.

Run the public API smoke example and contract tests on the target:

```sh
./scripts/ace-dev.sh public-api
./scripts/ace-dev.sh public-api-test
```

The contract test checks invalid sizes/ranges, null pointers, alignment, zero-byte no-ops, foreign-engine descriptor binding, unknown bindings, invalid dispatch arguments, push-constant size validation, upload/dispatch/download correctness, and resource lifetime after the owning `Engine` object is destroyed. These tests require a physical Vulkan compute device and are registered in the Development CTest preset.

An independent consumer project is provided in `examples/consumer`. CI installs ACE and builds that consumer with `find_package(ACE CONFIG REQUIRED)`, verifying the installed package boundary rather than only linking in-tree targets.

## P11 batched compute dispatch

`ComputeKernel::dispatchBatch()` records multiple dispatch commands into one Vulkan command buffer and submits once. Each command can provide its own workgroup dimensions and push-constant payload. The API waits for the single submission to complete before returning, preserving the existing synchronous resource-lifetime contract. Empty batches are rejected.

Example:

```cpp
const ace::DispatchCommand first{
    ace::DispatchSize{groupsX, 1, 1}, &constantsA, sizeof(constantsA)
};
const ace::DispatchCommand second{
    ace::DispatchSize{groupsX, 1, 1}, &constantsB, sizeof(constantsB)
};
kernel.dispatchBatch({first, second});
```

The push-constant pointers must remain valid during the call; ACE copies their values into the recorded command buffer. All buffers bound to the kernel must remain alive until the call returns.

P11 target validation passed on the physical Joyeuse / Adreno 618. CI run #78 also passed Development Debug and Production Release.

## P10 synchronous GPU buffer copy

The public Engine::copy(destination, source, byteCount, sourceOffset, destinationOffset) operation copies directly between device-local storage buffers without a host staging round-trip. It is synchronous and inserts conservative memory dependencies around the transfer: prior GPU writes are made visible to the copy, and the copied range is made visible to later GPU or host consumers.

The operation validates engine ownership, buffer validity, byte ranges, four-byte alignment, zero-byte no-op behavior, and distinct source/destination buffers. Its contract tests cover compute-write to transfer-read to host-read, cross-engine rejection, same-buffer rejection, out-of-range requests, and unaligned sizes.

Target validation:

```sh
./scripts/ace-dev.sh public-api-test
```

P10 is not complete until the new copy test passes on the physical Joyeuse / Adreno 618.


## P12 asynchronous compute submissions

The public API adds `ComputeKernel::dispatchAsync()` and `dispatchBatchAsync()`, returning a move-only `Submission`. Use `wait()` for blocking completion or `isComplete()` to poll the fence. Destroying a live submission waits automatically, so command buffers, descriptor pools, pipelines, buffers, and the Vulkan device are not released while the GPU may still use them.

Each asynchronous dispatch gets an immutable descriptor-set snapshot and retains the buffers referenced by that snapshot. Rebinding the kernel for a later dispatch therefore does not modify descriptors used by an earlier in-flight submission. Multiple submissions can be queued before waiting. Push-constant pointers need to remain valid only for the duration of the dispatch call because their bytes are copied while recording.

Example:

```cpp
auto first = kernel.dispatchAsync({groupsX, 1, 1}, &count, sizeof(count));
kernel.bindStorageBuffer(2, anotherOutput);
auto second = kernel.dispatchBatchAsync({commandA, commandB});

// CPU work can run here while the queue processes both submissions.
first.wait();
second.wait();
```

The Vulkan queue and command pool are externally synchronized. The engine serializes queue submission and command-pool allocation/free operations, while each submission owns its fence and command buffer until completion. Concurrent submissions on one queue are ordered by queue submission order; applications remain responsible for choosing appropriate buffer dependencies when dispatches access overlapping data.

Run the public API contract tests on Joyeuse:

```sh
./scripts/ace-dev.sh public-api-test
```

Validate the async API in Development Debug, then benchmark in an optimized Release build:

```sh
# Development Debug: physical-device correctness and lifetime tests
./scripts/ace-dev.sh public-api-test

# Release: build the performance benchmark without Debug instrumentation
cmake --preset performance
cmake --build --preset performance --target ace-async-dispatch-bench --parallel 4

# Run on the physical Adreno 618
./build/performance/ace-async-dispatch-bench --elements 262144 --warmup 3 --iterations 32
```

The dedicated `performance` preset keeps Release binaries separate from Development and Production directories. CI also compiles this Release benchmark target. The benchmark validates the result after each mode and reports synchronous per-dispatch latency, asynchronous CPU enqueue latency, queue/fence completion time, amortized completion time, and batch throughput. Run it with the same workload and similar thermal conditions when comparing revisions. It measures API/queue behavior, not shader-only execution time.

P12 is complete only after Development/Production CI, public API runtime tests, asynchronous lifetime tests, and the physical Joyeuse benchmark/test run succeed. Do not begin kernel performance tuning before that acceptance gate.


## P13 public Vulkan compute-device capabilities

The public `Engine::deviceSummary()` report exposes the selected device's queried compute limits and queue metadata without exposing Vulkan handles:

- Maximum workgroup count and local workgroup size for each axis.
- Maximum compute invocations per workgroup and shared-memory bytes.
- Maximum push-constant bytes and storage-buffer range.
- Compute queue-family index/count and timestamp-valid bits.
- GPU timestamp availability, derived from nonzero timestamp-valid bits.

These values come from the physical-device properties and selected compute queue already queried during engine initialization. P13 does not enable new Vulkan features or change dispatch behavior.

Validate on Joyeuse after building the Development configuration:

```sh
./scripts/ace-dev.sh build
./scripts/ace-dev.sh public-api-test
```

The public API test checks that mandatory limits are nonzero, all three workgroup axes are populated, and timestamp availability agrees with timestamp-valid bits. Host CI compilation does not replace this physical-device runtime test.

## Development and production mode

- Development: `CMAKE_BUILD_TYPE=Debug`, `ACE_DEVELOPMENT_MODE=ON` propagated to installed consumers, Vulkan validation requested when available, debug-utils when available, and SPIR-V validation.
- Production: `CMAKE_BUILD_TYPE=Release`, `ACE_DEVELOPMENT_MODE=OFF`, no GPU test registration or development-only shader validation.
- Physical-device tests run only through the Development preset on a real Vulkan compute device. CI compile/package checks are not treated as Adreno runtime validation.
