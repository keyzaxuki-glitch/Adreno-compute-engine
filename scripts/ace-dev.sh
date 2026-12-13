#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BUILD_DIR="$ROOT/build/development"
JOBS=${ACE_BUILD_JOBS:-2}

usage() {
    cat <<'USAGE'
ACE Development Mode (Debug only)

Usage:
  ./scripts/ace-dev.sh check
  ./scripts/ace-dev.sh configure
  ./scripts/ace-dev.sh build [cmake-build-options]
  ./scripts/ace-dev.sh test
  ./scripts/ace-dev.sh device-info [args...]
  ./scripts/ace-dev.sh buffer-test
  ./scripts/ace-dev.sh vector-add-test
  ./scripts/ace-dev.sh kernel-test
  ./scripts/ace-dev.sh public-api
  ./scripts/ace-dev.sh public-api-test
  ./scripts/ace-dev.sh benchmark <copy|reduction|matmul|matmul-tiled|matmul-tiled-8|matmul-tiled-16|matmul-tiled-16-baseline|matmul-register2x16|matmul-tiled-32> [args...]
  ./scripts/ace-dev.sh async-benchmark [--elements N] [--warmup N] [--iterations N]

matmul-tiled-16 temporarily resolves to matmul-register2x16.
Use matmul-tiled-16-baseline (or legacy matmul-tiled) for the original 16x16 kernel.

The script refuses to build or run from a Production/Release build directory.

Physical Adreno 618 release gate (see README section 13):
  cmake -S . -B build/physical -G Ninja -DCMAKE_BUILD_TYPE=Debug \
    -DACE_DEVELOPMENT_MODE=ON -DACE_ENABLE_GPU_TESTS=ON \
    -DACE_REQUIRE_CANDIDATE_COVERAGE=ON
  cmake --build build/physical --parallel 4
  ctest --test-dir build/physical --output-on-failure
USAGE
}

check_tools() {
    missing=0
    for tool in cmake ninja c++ glslangValidator spirv-val; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "Missing development dependency: $tool" >&2
            missing=1
        fi
    done
    if [ "$missing" -ne 0 ]; then
        echo "Install the missing build tools, Vulkan development files, and SPIR-V Tools." >&2
        return 1
    fi
}

configure_dev() {
    check_tools
    cd "$ROOT"
    cmake --preset development
}

ensure_dev_config() {
    check_tools
    if [ ! -f "$BUILD_DIR/CMakeCache.txt" ]; then
        configure_dev
    fi

    if ! grep -qx 'ACE_DEVELOPMENT_MODE:BOOL=ON' "$BUILD_DIR/CMakeCache.txt" ||
       ! grep -qx 'CMAKE_BUILD_TYPE:STRING=Debug' "$BUILD_DIR/CMakeCache.txt" ||
       ! grep -qx 'ACE_VALIDATE_SPIRV:BOOL=ON' "$BUILD_DIR/CMakeCache.txt" ||
       ! grep -qx 'ACE_ENABLE_GPU_TESTS:BOOL=ON' "$BUILD_DIR/CMakeCache.txt"; then
        echo "Refusing to continue: $BUILD_DIR is not a validated Development/Debug build." >&2
        echo "Remove that build directory or run: ./scripts/ace-dev.sh configure" >&2
        return 1
    fi
}

build_all() {
    ensure_dev_config
    cd "$ROOT"
    cmake --build "$BUILD_DIR" --parallel "$JOBS" "$@"
}

run_target() {
    target=$1
    shift
    ensure_dev_config
    cd "$ROOT"
    cmake --build "$BUILD_DIR" --parallel "$JOBS" --target "$target"
    executable="$BUILD_DIR/$target"
    if [ ! -x "$executable" ]; then
        echo "Expected executable was not produced: $executable" >&2
        return 1
    fi
    "$executable" "$@"
}

command_name=${1:-help}
if [ "$#" -gt 0 ]; then shift; fi

case "$command_name" in
    help|-h|--help)
        usage
        ;;
    check)
        check_tools
        echo "Development build dependencies: OK"
        ;;
    configure)
        configure_dev
        ;;
    build)
        build_all "$@"
        ;;
    test)
        ensure_dev_config
        cd "$ROOT"
        cmake --build "$BUILD_DIR" --parallel "$JOBS"
        ctest --test-dir "$BUILD_DIR" --output-on-failure
        ;;
    device-info)
        run_target ace-device-info "$@"
        ;;
    buffer-test)
        run_target ace-buffer-test "$@"
        ;;
    vector-add-test)
        run_target ace-vector-add-test "$@"
        ;;
    kernel-test)
        run_target ace-kernel-test "$@"
        ;;
    public-api)
        run_target ace-vector-add-example "$@"
        ;;
    public-api-test)
        run_target ace-public-api-test "$@"
        ;;
    benchmark)
        run_target ace-kernel-bench "$@"
        ;;
    async-benchmark)
        run_target ace-async-dispatch-bench "$@"
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
