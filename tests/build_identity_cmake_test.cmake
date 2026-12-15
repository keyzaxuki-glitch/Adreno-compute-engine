if(NOT DEFINED ACE_SOURCE_DIR OR NOT DEFINED ACE_IDENTITY_SCRIPT OR
   NOT DEFINED GIT_EXECUTABLE OR NOT DEFINED CMAKE_COMMAND OR
   NOT DEFINED TEST_ROOT)
    message(FATAL_ERROR "identity CMake regression arguments missing")
endif()

file(REMOVE_RECURSE "${TEST_ROOT}")
file(MAKE_DIRECTORY "${TEST_ROOT}/repo")
set(repo "${TEST_ROOT}/repo")
set(state_file "${TEST_ROOT}/snapshot.txt")
set(identity_args
    "-DACE_SOURCE_DIR=${repo}"
    "-DACE_STATE_FILE=${state_file}"
    "-DGIT_EXECUTABLE=${GIT_EXECUTABLE}")

# The regression drives the production ACEIdentity.cmake, so a stale revision
# must fail exactly the way a real incremental build fails.
function(git)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${repo}"
            -c user.name=ACE -c user.email=ace@example.invalid ${ARGN}
        RESULT_VARIABLE result ERROR_VARIABLE error OUTPUT_QUIET)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "git ${ARGN} failed: ${error}")
    endif()
endfunction()

function(head out)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${repo}" rev-parse HEAD
        OUTPUT_VARIABLE value OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "cannot read HEAD")
    endif()
    set(${out} "${value}" PARENT_SCOPE)
endfunction()

function(snapshot revision)
    execute_process(COMMAND "${CMAKE_COMMAND}" -DACE_MODE=snapshot ${identity_args}
            "-DACE_EXPECTED_REVISION=${revision}"
            -P "${ACE_IDENTITY_SCRIPT}"
        RESULT_VARIABLE result ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "snapshot for ${revision} failed: ${error}")
    endif()
endfunction()

function(expect_verified revision label)
    execute_process(COMMAND "${CMAKE_COMMAND}" -DACE_MODE=verify ${identity_args}
            "-DACE_EXPECTED_REVISION=${revision}"
            -P "${ACE_IDENTITY_SCRIPT}"
        RESULT_VARIABLE result ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "identity verification should pass (${label}): ${error}")
    endif()
endfunction()

function(expect_rejected revision label)
    execute_process(COMMAND "${CMAKE_COMMAND}" -DACE_MODE=verify ${identity_args}
            "-DACE_EXPECTED_REVISION=${revision}"
            -P "${ACE_IDENTITY_SCRIPT}"
        RESULT_VARIABLE result ERROR_VARIABLE error)
    if(result EQUAL 0)
        message(FATAL_ERROR "identity verification should fail (${label})")
    endif()
endfunction()

git(init -q)
git(commit --allow-empty -qm revision-A)
head(revision_a)
snapshot("${revision_a}")
expect_verified("${revision_a}" "clean revision A")

git(commit --allow-empty -qm revision-B)
head(revision_b)
if(revision_a STREQUAL revision_b)
    message(FATAL_ERROR "test revisions are not distinct")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -DACE_MODE=verify ${identity_args}
        "-DACE_EXPECTED_REVISION=${revision_a}"
        -P "${ACE_IDENTITY_SCRIPT}"
    RESULT_VARIABLE stale_result ERROR_VARIABLE stale_error)
if(stale_result EQUAL 0 OR NOT stale_error MATCHES "stale source identity")
    message(FATAL_ERROR "stale configured revision was not rejected: ${stale_error}")
endif()

snapshot("${revision_b}")
expect_verified("${revision_b}" "clean revision B")

# Relevant untracked input: recorded, not rejected.
file(WRITE "${repo}/internal/input.cpp" "one\n")
expect_rejected("${revision_b}" "new relevant untracked input")
snapshot("${revision_b}")
expect_verified("${revision_b}" "untracked input recorded in snapshot")

# mtime alone must not change identity.
file(TOUCH "${repo}/internal/input.cpp")
expect_verified("${revision_b}" "mtime-only change")

# Non-input trees and campaign output must not affect identity.
file(WRITE "${repo}/docs/note.md" "docs\n")
file(MAKE_DIRECTORY "${repo}/benchmarks/results")
file(WRITE "${repo}/benchmarks/results/run.csv" "result\n")
file(WRITE "${repo}/tests/extra.cpp" "test\n")
expect_verified("${revision_b}" "docs, results and tests excluded")

# Content changes must change identity even with identical size.
file(WRITE "${repo}/internal/input.cpp" "two\n")
expect_rejected("${revision_b}" "content change")
snapshot("${revision_b}")
expect_verified("${revision_b}" "content change recorded")
file(WRITE "${repo}/internal/input.cpp" "two\n")
file(TOUCH "${repo}/internal/input.cpp")
expect_verified("${revision_b}" "rewriting identical content")

# Staged-only change is a source change.
git(add internal/input.cpp)
expect_rejected("${revision_b}" "staged input")
snapshot("${revision_b}")
expect_verified("${revision_b}" "staged input recorded")
git(commit -qm revision-C)
head(revision_c)
snapshot("${revision_c}")
expect_verified("${revision_c}" "committed input")

# Tracked dirty and deleted inputs are recorded as source state.
file(WRITE "${repo}/internal/input.cpp" "three\n")
expect_rejected("${revision_c}" "dirty tracked input")
snapshot("${revision_c}")
expect_verified("${revision_c}" "dirty tracked input recorded")
file(REMOVE "${repo}/internal/input.cpp")
expect_rejected("${revision_c}" "deleted tracked input")
snapshot("${revision_c}")
expect_verified("${revision_c}" "deleted tracked input recorded")

message(STATUS "Stale-SHA and source-state CMake checks passed")
