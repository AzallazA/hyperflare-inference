# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forward caches track execution sources independently of terminal presentation."""

from types import SimpleNamespace

import flashinfer
import pytest

from ignition.preparation import aot
from ignition.preparation.source_identity import source_roots


def test_presentation_edits_preserve_forward_cache_but_execution_edits_invalidate(tmp_path, monkeypatch):
    core = tmp_path / "ignition"
    preparation = core / "preparation"
    preparation.mkdir(parents=True)
    cli = core / "cli"
    cli.mkdir()
    (cli / "main.py").write_text("cli = 1\n")
    backend = preparation / "aot.py"
    backend.write_text("backend = 1\n")
    kv_codec_cu = preparation / "kv_codec_gpu.cu"
    kv_codec_cu.write_text("__global__ void kv_v1() {}\n")
    progress = core / "progress.py"
    progress.write_text("splash = 'sun'\n")
    entrypoint = core / "__main__.py"
    entrypoint.write_text("port = 8000\n")
    publication = preparation / "core_file.py"
    publication.write_text("threads = 1\n")
    kernels = tmp_path / "flashinfer"
    (kernels / "data" / "csrc").mkdir(parents=True)
    (kernels / "data" / "include").mkdir(parents=True)
    operator = kernels / "operator.py"
    operator.write_text("kernel = 1\n")
    fi_cu = kernels / "data" / "csrc" / "op.cu"
    fi_cu.write_text("void op_v1() {}\n")
    fi_cuh = kernels / "data" / "include" / "op.cuh"
    fi_cuh.write_text("#define OP_VER 1\n")
    external = tmp_path / "external_recipes"
    external.mkdir()
    recipe = external / "recipe.py"
    recipe.write_text("recipe = 1\n")
    recipe_cu = external / "kernel.cu"
    recipe_cu.write_text("void r_v1() {}\n")
    recipe_cpp = external / "helper.cpp"
    recipe_cpp.write_text("int h_v1() { return 1; }\n")
    recipe_hpp = external / "helper.hpp"
    recipe_hpp.write_text("#define H_VER 1\n")
    monkeypatch.setattr(aot, "__file__", str(backend))
    monkeypatch.setattr(flashinfer, "__file__", str(kernels / "__init__.py"))
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96))

    def root():
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root

    original = root()
    progress.write_text("splash = 'solar flare'\n")
    entrypoint.write_text("port = 8001\n")
    publication.write_text("threads = 16\n")
    (cli / "main.py").write_text("cli = 2\n")
    assert root() == original
    backend.write_text("backend = 2\n")
    changed = root()
    assert changed != original
    kv_codec_cu.write_text("__global__ void kv_v2() {}\n")
    after_kv_cu = root()
    assert after_kv_cu != changed
    operator.write_text("kernel = 2\n")
    after_kernel = root()
    assert after_kernel != after_kv_cu
    fi_cu.write_text("void op_v2() {}\n")
    after_fi_cu = root()
    assert after_fi_cu != after_kernel
    fi_cuh.write_text("#define OP_VER 2\n")
    after_fi_cuh = root()
    assert after_fi_cuh != after_fi_cu
    with source_roots((("external_recipes", external),)):
        with_external = root()
        assert with_external != after_fi_cuh
        recipe.write_text("recipe = 2\n")
        after_recipe_py = root()
        assert after_recipe_py != with_external
        recipe_cu.write_text("void r_v2() {}\n")
        after_recipe_cu = root()
        assert after_recipe_cu != after_recipe_py
        recipe_cpp.write_text("int h_v2() { return 2; }\n")
        after_recipe_cpp = root()
        assert after_recipe_cpp != after_recipe_cu
        recipe_hpp.write_text("#define H_VER 2\n")
        assert root() != after_recipe_cpp
    with source_roots((("missing", tmp_path / "does_not_exist"),)):
        with pytest.raises(ValueError, match="does not exist"):
            root()


def test_forward_cache_hashes_execution_b12x_env_and_ignores_host_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM121", major=12, minor=1, multi_processor_count=48))
    for name in list(aot.os.environ):
        if name.startswith("B12X_"):
            monkeypatch.delenv(name, raising=False)

    def root():
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0", root=tmp_path).root

    base = root()
    # Host-local cache dirs, worker counts, and logging flags must not perturb cache identity.
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "host-a"))
    monkeypatch.setenv("B12X_COMPILE_WORKERS", "4")
    monkeypatch.setenv("B12X_LOG_CUTE_COMPILES", "1")
    assert root() == base
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "host-b"))
    assert root() == base

    # Execution-affecting B12X_* variables must partition the forward cache.
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", "1")
    with_a4 = root()
    assert with_a4 != base
    monkeypatch.setenv("B12X_W4A16_SMALL_M_HOST_BARRIER_RESET", "0")
    with_both = root()
    assert with_both != with_a4 and with_both != base


def test_save_compiled_function_is_atomic_on_write_failure(tmp_path):
    target = tmp_path / "forward.bin"
    target.write_bytes(b"existing-good-bytes")

    class FailingArtifact:
        def save_compiled_function(self, destination):
            aot.Path(destination).write_bytes(b"partial")
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        aot._save_compiled_function(FailingArtifact(), target)

    assert target.read_bytes() == b"existing-good-bytes"
    assert list(tmp_path.glob("*.tmp")) == []

    class WorkingArtifact:
        def save_compiled_function(self, destination):
            aot.Path(destination).write_bytes(b"replacement-bytes")

    aot._save_compiled_function(WorkingArtifact(), target)
    assert target.read_bytes() == b"replacement-bytes"
    assert list(tmp_path.glob("*.tmp")) == []


def test_forward_cache_recovers_from_corrupt_cached_bin_on_restore(tmp_path, monkeypatch):
    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.device = aot.torch.device("cpu")
    cache.options = {}

    corrupt = tmp_path / "corrupt.bin"
    corrupt.write_bytes(b"truncated-not-a-valid-compiled-forward")

    # Opportunistic restore (required=False) treats corrupt entries as a miss and unlinks them.
    assert cache._load(lambda: None, corrupt, required=False) is None
    assert not corrupt.exists()

    # Required loads (fresh compile or peer transfer) must still fail loudly.
    corrupt.write_bytes(b"truncated-not-a-valid-compiled-forward")
    with pytest.raises(Exception):
        cache._load(lambda: None, corrupt, required=True)
    assert corrupt.exists()

    # Out-of-memory failures are never swallowed as corrupt cache entries.
    monkeypatch.setattr(aot.torch.compiler, "load_compiled_function",
                        lambda _file: (_ for _ in ()).throw(MemoryError("host oom")))
    with pytest.raises(MemoryError, match="host oom"):
        cache._load(lambda: None, corrupt, required=False)
    assert corrupt.exists()
