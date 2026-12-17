# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

"""Repository rule exposing the local Python toolchain and C/NumPy headers."""

def _local_python_impl(repository_ctx):
    python_bin = repository_ctx.which("python3") or repository_ctx.which("python")
    if not python_bin:
        fail("Could not find python3 or python on PATH.")

    res = repository_ctx.execute([
        python_bin,
        "-c",
        """import sysconfig
inc = sysconfig.get_path('include') or ''
platinc = sysconfig.get_path('platinclude') or ''
try:
    import numpy
    np_inc = numpy.get_include()
except Exception:
    np_inc = ''
print(inc)
print(platinc)
print(np_inc)
""",
    ])
    if res.return_code != 0:
        fail("Failed to query Python include paths: " + res.stderr)

    lines = [line.strip() for line in res.stdout.splitlines()]
    inc = lines[0] if len(lines) > 0 else ""
    platinc = lines[1] if len(lines) > 1 else ""
    np_inc = lines[2] if len(lines) > 2 else ""

    includes = []
    globs = []
    if inc:
        repository_ctx.symlink(inc, "python_include")
        includes.append("python_include")
        globs.append("python_include/**/*.h")
    if platinc and platinc != inc:
        repository_ctx.symlink(platinc, "python_platinclude")
        includes.append("python_platinclude")
        globs.append("python_platinclude/**/*.h")
    if np_inc:
        repository_ctx.symlink(np_inc, "numpy_include")
        includes.append("numpy_include")
        globs.append("numpy_include/**/*.h")

    repository_ctx.file(
        "BUILD.bazel",
        """load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:py_runtime.bzl", "py_runtime")
load("@rules_python//python:py_runtime_pair.bzl", "py_runtime_pair")

cc_library(
    name = "headers",
    hdrs = glob({globs}, allow_empty = True),
    includes = {includes},
    visibility = ["//visibility:public"],
)

py_runtime(
    name = "py3_runtime",
    interpreter_path = {python_bin},
    python_version = "PY3",
)

py_runtime_pair(
    name = "py_runtime_pair",
    py3_runtime = ":py3_runtime",
)

toolchain(
    name = "toolchain",
    toolchain = ":py_runtime_pair",
    toolchain_type = "@rules_python//python:toolchain_type",
)
""".format(
            globs = repr(globs),
            includes = repr(includes),
            python_bin = repr(str(python_bin)),
        ),
    )

_local_python = repository_rule(
    implementation = _local_python_impl,
    local = True,
)

def _local_python_ext_impl(_module_ctx):
    _local_python(name = "local_python")

local_python = module_extension(
    implementation = _local_python_ext_impl,
)
