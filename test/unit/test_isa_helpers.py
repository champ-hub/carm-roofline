from __future__ import annotations

import argparse

from typing import Any

import pytest

from carm_roofline.benchmark.benchmarking import LoadStoreRatio, arith_mem_ratio_type
from carm_roofline.benchmark.generation.code_gen import instruction as inst
from carm_roofline.benchmark.generation.code_gen.register import RegisterCollection
from carm_roofline.benchmark.generation.parameters import BenchParamError, MemoryBenchmarkParams
from carm_roofline.core import ArithmeticIntensity, ArithmeticOperation, Bytes, DataType, MemoryOperation
from carm_roofline.isa.base import BaseISA, InlineASM

pytestmark = pytest.mark.unit


class DummyISA(BaseISA):
    name = "dummy"
    family = "dummy"
    max_branch_insts = 64
    max_mem_offset_bytes = 32
    max_immediate = 16
    instruction_limit = 64
    unroll_loop = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


def test_split_loop_no_inner() -> None:
    isa = DummyISA()

    config = isa._split_loop(num_ops=10, max_loop_size=32)

    assert config.instance_inner_loop is False
    assert config.inner_repeats == 0
    assert config.outer_repeats == 10
    assert config.num_iterations == 0


def test_split_loop_with_inner() -> None:
    isa = DummyISA()

    config = isa._split_loop(num_ops=70, max_loop_size=32)

    assert config.instance_inner_loop is True
    assert config.inner_repeats == 32
    assert config.outer_repeats == 6
    assert config.num_iterations == 2


def test_validate_memory_size() -> None:
    isa = DummyISA()

    params = MemoryBenchmarkParams(
        data_type=DataType.f32,
        thread_affinity=[0],
        load_store_ratio=LoadStoreRatio(1, 1),
        size_per_thread=Bytes(64),
        memory_level_name="L1",
    )

    info = isa._validate_memory_size(
        params,
        bytes_per_inst=4,
        num_loads_per_repeat=1,
        num_stores_per_repeat=1,
    )

    assert info.repeats == 8
    assert info.bytes_per_repeat == 8
    assert info.actual_working_set_size == 64


def test_validate_memory_size_too_small() -> None:
    isa = DummyISA()

    params = MemoryBenchmarkParams(
        data_type=DataType.f32,
        thread_affinity=[0],
        load_store_ratio=LoadStoreRatio(1, 1),
        size_per_thread=Bytes(7),
        memory_level_name="L1",
    )

    with pytest.raises(BenchParamError, match="too small"):
        isa._validate_memory_size(
            params,
            bytes_per_inst=4,
            num_loads_per_repeat=1,
            num_stores_per_repeat=1,
        )


def test_calculate_loop_configuration_ptr_offset() -> None:
    isa = DummyISA()

    params = MemoryBenchmarkParams(
        data_type=DataType.f32,
        thread_affinity=[0],
        load_store_ratio=LoadStoreRatio(1, 0),
        size_per_thread=Bytes(256),
        memory_level_name="L1",
    )

    load_format = inst.Memory("ld {reg}, {off}({ptr})")

    config = isa._calculate_loop_configuration(
        params=params,
        repeats=100,
        insts_per_repeat=1,
        branch_distance_limit=16,
        bytes_per_inst=4,
        load_format=load_format,
    )

    assert config.block_size_offsets == 8
    assert config.bytes_per_block == 32
    assert config.mem_insts_per_loop == 8
    assert config.max_loop_size == 8
    assert config.instance_inner_loop is True
    assert config.inner_repeats == 8
    assert config.outer_repeats == 4


def test_calculate_loop_configuration_ptr_only_requires_unroll() -> None:
    isa = DummyISA()

    params = MemoryBenchmarkParams(
        data_type=DataType.f32,
        thread_affinity=[0],
        load_store_ratio=LoadStoreRatio(1, 0),
        size_per_thread=Bytes(256),
        memory_level_name="L1",
    )

    load_format = inst.Memory("ld {reg}, ({ptr})")

    with pytest.raises(BenchParamError, match="loop unrolling"):
        isa._calculate_loop_configuration(
            params=params,
            repeats=10,
            insts_per_repeat=1,
            branch_distance_limit=16,
            bytes_per_inst=4,
            load_format=load_format,
        )


def test_calculate_loop_configuration_ptr_only_with_unroll() -> None:
    isa = DummyISA()
    isa.unroll_loop = True

    params = MemoryBenchmarkParams(
        data_type=DataType.f32,
        thread_affinity=[0],
        load_store_ratio=LoadStoreRatio(1, 0),
        size_per_thread=Bytes(256),
        memory_level_name="L1",
    )

    load_format = inst.Memory("ld {reg}, ({ptr})")

    config = isa._calculate_loop_configuration(
        params=params,
        repeats=20,
        insts_per_repeat=1,
        branch_distance_limit=10,
        bytes_per_inst=4,
        load_format=load_format,
    )

    assert config.block_size_offsets == 1
    assert config.bytes_per_block == 4
    assert config.mem_insts_per_loop == 5
    assert config.max_loop_size == 5


def test_format_iasm_input_default() -> None:
    isa = DummyISA()

    var = InlineASM.Input(c_name="num_reps", asm_name="num_reps")

    assert isa.format_iasm_input(var) == "%[num_reps]"


def test_offsets_use_bytes_per_inst() -> None:
    isa = DummyISA()

    assert isa.bytes_per_inst(DataType.f32) == 4
    assert isa.max_unique_offsets(DataType.f32) == 8
    assert isa.offset_increment(DataType.f32) == 4


def test_inline_asm_formatting() -> None:
    asm = InlineASM(
        asm=["add r0, r1", "sub r2, r3"],
        inputs=[InlineASM.Input(c_name="data_ptr", asm_name="data_ptr")],
        clobbers=RegisterCollection("r{}", [0, 1]),
    )

    formatted = asm.format()

    assert "__asm__ __volatile__" in formatted
    assert '"add r0, r1\\n\\t"' in formatted
    assert '"sub r2, r3\\n\\t"' in formatted
    assert ': [data_ptr] "m" (data_ptr)' in formatted
    assert ': "r0", "r1"' in formatted
    assert asm.as_function_body() == formatted


@pytest.mark.parametrize("value", ["invalid", "2", "2:3:4", "0:1", "1:0", "-1:2"])
def test_arith_mem_ratio_type_rejects_invalid_values(value: str) -> None:
    """Arithmetic-memory ratios require two positive integers."""
    with pytest.raises(argparse.ArgumentTypeError):
        arith_mem_ratio_type(value)


def test_arith_mem_ratio_type_parses_positive_values() -> None:
    """Arithmetic-memory ratios preserve both values."""
    assert arith_mem_ratio_type("2:3") == (2, 3)


def test_build_mixed_schedule_appends_memory_remainder() -> None:
    """Low-AI schedules append complete memory patterns after balanced units."""
    schedule = DummyISA._build_mixed_schedule(
        ArithmeticOperation.fma, LoadStoreRatio(2, 1), (2, 3), 4, 4
    )
    unit = [MemoryOperation.ld, MemoryOperation.ld, MemoryOperation.st, ArithmeticOperation.fma, ArithmeticOperation.fma]
    assert schedule == unit * 2 + [MemoryOperation.ld, MemoryOperation.ld, MemoryOperation.st, MemoryOperation.ld, MemoryOperation.ld, MemoryOperation.st]


def test_build_mixed_schedule_appends_arithmetic_remainder() -> None:
    """High-AI schedules append arithmetic instructions after balanced units."""
    schedule = DummyISA._build_mixed_schedule(
        ArithmeticOperation.fma, LoadStoreRatio(2, 1), (2, 3), 6, 2
    )
    unit = [MemoryOperation.ld, MemoryOperation.ld, MemoryOperation.st, ArithmeticOperation.fma, ArithmeticOperation.fma]
    assert schedule == unit * 2 + [ArithmeticOperation.fma, ArithmeticOperation.fma]


def _mixed_memory_params(size: int = 4096) -> MemoryBenchmarkParams:
    return MemoryBenchmarkParams(
        data_type=DataType.f32,
        thread_affinity=[0],
        load_store_ratio=LoadStoreRatio(2, 1),
        size_per_thread=Bytes(size),
        memory_level_name="L1",
    )


@pytest.mark.parametrize("requested_ai", [0.125, 2 / 3, 4.0])
def test_plan_mixed_uses_one_sided_remainders(requested_ai: float) -> None:
    """Mixed planning preserves balanced units and one-sided remainders."""
    isa = DummyISA()
    params = isa.plan_mixed(
        _mixed_memory_params(), ArithmeticOperation.fma, (2, 3), ArithmeticIntensity(requested_ai), 0
    )
    arithmetic = params.num_arithmetic_instructions
    patterns = params.memory_pattern_repeats
    achieved = params.achieved_arithmetic_intensity
    body_budget = min((isa.max_branch_insts - 7) // 2, isa.instruction_limit // 2)
    assert arithmetic > 0
    assert patterns > 0
    assert arithmetic + 2 * 3 * patterns <= body_budget
    assert achieved == ArithmeticIntensity(arithmetic * 2 / (patterns * 3 * 4))
    balanced_units = min(arithmetic // 2, patterns)
    assert arithmetic == balanced_units * 2 or patterns == balanced_units


def test_plan_mixed_prefers_maximum_balanced_units() -> None:
    """An exact balanced AI tie selects the largest balanced block."""
    params = DummyISA().plan_mixed(
        _mixed_memory_params(), ArithmeticOperation.fma, (2, 3), ArithmeticIntensity(1 / 3), 0
    )
    arithmetic = params.num_arithmetic_instructions
    patterns = params.memory_pattern_repeats
    assert (arithmetic, patterns) == (6, 3)


@pytest.mark.parametrize(("size", "max_patterns"), [(12, 1), (23, 1), (24, 2)])
@pytest.mark.parametrize("requested_ai", [0.01, 4.0])
def test_plan_mixed_fits_working_set(size: int, max_patterns: int, requested_ai: float) -> None:
    params = DummyISA().plan_mixed(
        _mixed_memory_params(size), ArithmeticOperation.fma, (2, 3), ArithmeticIntensity(requested_ai), 0
    )
    assert 1 <= params.memory_pattern_repeats <= max_patterns
    assert params.memory_pattern_repeats * 12 <= size
    if requested_ai == 0.01:
        assert params.memory_pattern_repeats == max_patterns


def test_plan_mixed_rejects_working_set_smaller_than_one_pattern() -> None:
    with pytest.raises(BenchParamError, match="cannot generate mixed benchmark"):
        DummyISA().plan_mixed(
            _mixed_memory_params(11), ArithmeticOperation.fma, (2, 3), ArithmeticIntensity(0.01), 0
        )
