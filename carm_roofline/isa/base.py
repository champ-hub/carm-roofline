from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import lcm, log
from typing import TYPE_CHECKING, Any, ClassVar

from carm_roofline.benchmark.generation.code_gen import ControlInstructions, TypedInstructions, instruction as inst
from carm_roofline.benchmark.generation.code_gen.register import CyclicRegisterSet, HelperRegisterSet, TypedRegisterSets
from carm_roofline.benchmark.generation.parameters import (
    ArithmeticBenchmarkParams,
    BenchParamError,
    MemoryBenchmarkParams,
    MemoryLayoutMode,
    MixedBenchmarkParams,
)
from carm_roofline.core import ArithmeticIntensity, ArithmeticOperation, Bytes, DataType, MemoryOperation, Operations
from carm_roofline.output_utils import debug
from carm_roofline.test_bench.builder import RuntimeRequirement

if TYPE_CHECKING:
    from carm_roofline.architecture import Architecture
    from carm_roofline.context import CARMContext
    from carm_roofline.test_bench.builder import MicrobenchmarkFunctionSpec


@dataclass
class LoopSplitConfig:
    """Configuration for splitting operations into inner/outer loops."""

    instance_inner_loop: bool
    inner_repeats: int
    outer_repeats: int
    num_iterations: int


@dataclass
class SizeInfo:
    """Derived sizes for memory benchmark generation."""

    repeats: int
    bytes_per_repeat: int
    actual_working_set_size: int
    read_array_size: int
    "Total bytes needed for the read (load) buffer: repeats * num_ld * bytes_per_inst"
    write_array_size: int
    "Total bytes needed for the write (store) buffer: repeats * num_st * bytes_per_inst"


@dataclass
class LoopConfig:
    """Loop configuration for memory benchmark generation."""

    block_size_offsets: int
    bytes_per_block: int
    mem_insts_per_loop: int
    max_loop_size: int
    num_iterations: int
    instance_inner_loop: bool
    inner_repeats: int
    outer_repeats: int
    loop_instruction_limit: int


@dataclass
class InlineASM:
    @dataclass
    class Input:
        c_name: str
        asm_name: str

    asm: list[str]
    inputs: list[Input]
    clobbers: Iterable[str]

    def format(self) -> str:
        indent = " " * 4

        # Assembly with quotes, \n\t
        processed_asm = "".join(f'{indent * 2}"{s}\\n\\t"\n' for s in self.asm)
        inputs = ", ".join(f'[{v.asm_name}] "m" ({v.c_name})' for v in self.inputs)
        clobbers = ", ".join(f'"{r}"' for r in self.clobbers)

        return (
            f"{indent}__asm__ __volatile__ (\n"
            f"{processed_asm}"
            # Outputs
            f"{indent * 2}:\n"
            # Input variables
            f"{indent * 2}: {inputs}\n"
            # Clobbers
            f"{indent * 2}: {clobbers}\n"
            f"{indent});\n"
        )

    def as_function_body(self) -> str:
        """Format inline assembly as the body of a static function."""
        return self.format()


def _add_if(condition: bool, *asm: str) -> list[str]:
    return list(asm) if condition else []


class BaseISA:
    INNER_LOOP_LABEL = "inner_loop%="
    OUTER_LOOP_LABEL = "outer_loop%="
    name: str
    "Identifier name, e.g., 'rvv' or 'avx2'."
    family: str
    "ISA family name, e.g., 'riscv', 'x86'. ISAs within the same family should be generally compatible."
    max_branch_insts: int
    "Maximum branch distance in number of instructions"
    max_mem_offset_bytes: int
    "Maximum memory offset of memory instructions, in bytes"
    # TODO: deprecate this?
    max_immediate: int
    "Maximum value for an immediate value, for the purposes of pointer incrementation"
    unroll_loop: bool = False
    """Whether to unroll loops in generated benchmarks, instancing multiple pointer increments per loop iteration.
    Only affects the memory benchmark."""
    # Fits in a Gracemont uop cache (512 entries)
    instruction_limit: int = 512
    "Maximum number of instructions in a benchmark (inner + outer loops combined)"
    minimum_arithmetic_instructions: int = 1
    "Minimum unrolled arithmetic work per repetition."
    runtime_requirements: frozenset[RuntimeRequirement] = frozenset()

    # Registry of concrete ISA implementations, populated via __init_subclass__

    _registry: ClassVar[dict[str, type[BaseISA]]] = {}
    _aliases: ClassVar[dict[str, str]] = {
        "x86_scalar": "x86",
        "x86_sse": "sse",
        "x86_avx": "avx",
        "x86_avx2": "avx2",
        "x86_avx512": "avx512",
        "x86_amx": "amx",
        "x86_amx_fp16": "amx_fp16",
        "arm_scalar": "arm",
        "arm_neon": "neon",
        "arm_sve": "sve",
        "riscv_scalar": "riscv",
        "riscv_rvv_0_7_1": "rvv071",
        "riscv_rvv": "rvv",
    }

    def __init_subclass__(cls, register: bool = False, **kwargs: Any) -> None:
        """Auto-register concrete ISA subclasses when they pass register=True."""
        super().__init_subclass__(**kwargs)
        if register:
            cls._registry[cls.name] = cls

    @classmethod
    def from_name(cls, name: str) -> type[BaseISA]:
        """Look up an ISA class by its canonical name or a legacy name."""
        return cls._registry[cls._aliases.get(name, name)]

    @classmethod
    def canonical_name(cls, name: str) -> str:
        """Return the registered name for an alias, or leave unknown names unchanged."""
        return cls.from_name(name).name if cls.exists(name) else name

    @classmethod
    def names(cls) -> list[str]:
        """Return sorted list of all registered ISA name strings."""
        return sorted(cls._registry)

    @classmethod
    def all(cls) -> tuple[type[BaseISA], ...]:
        """Return tuple of all registered ISA classes."""
        return tuple(cls._registry.values())

    @classmethod
    def exists(cls, name: str) -> bool:
        """Check if an ISA name is registered."""
        return cls._aliases.get(name, name) in cls._registry

    bench_instructions: TypedInstructions
    control_instructions: ControlInstructions
    "Formats for control instructions (branches, pointer arithmetic, etc.)"
    helper_registers: HelperRegisterSet
    "Registers for iterators, pointers, etc. (immutable, shared across instances)"

    @classmethod
    def from_architecture(cls, arch: Architecture) -> BaseISA:
        """Create an ISA instance with architecture-specific configuration.

        Default implementation for scalar ISAs that need no special initialization.
        Override in subclasses that require architecture-specific parameters
        (e.g., vector ISAs that need vector length).

        Args:
            arch: Architecture instance with detected/specified hardware parameters.

        Returns:
            Initialized ISA instance configured for the target architecture.
        """
        return cls()

    def __init__(self, **kwargs: Any):
        """
        ISA configuration and metadata for benchmark generation. This class encapsulates parameters and register/
        instruction set selections used to generate microbenchmarks. It holds limits and formats that guide how
        instruction streams and loops are constructed.

        ### Benchmark Register Management (IMPORTANT):
        `bench_registers` must be initialized in `__init__` of each concrete ISA class (not as a class attribute)
        because:
        - RegisterSets contain mutable state: `CyclicRegisterSet` maintains a `running_index` counter that cycles
            through registers
        - Each instance needs its own independent register counter to ensure deterministic code generation
        - Sharing mutable state as a class attribute would cause different instances to interfere with each other
        - Always use `CyclicRegisterSet` for benchmark registers to enable proper register cycling

        Example (DO NOT make this a class attribute):
        ```python
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.bench_registers = TypedRegisterSets({
                DataType.f32: CyclicRegisterSet("xmm{}", [(0, 16)]),
                DataType.f64: CyclicRegisterSet("xmm{}", [(0, 16)]),
            })
        ```

        ### Keyword arguments (optional):
        - `instruction_limit` (int): Maximum total number of instructions
            allowed in a generated benchmark (sum of inner and outer loop bodies).
            Defaults to 2048.
        """

        self.bench_registers: TypedRegisterSets
        "Benchmark registers with mutable cycling state (must be instance-level, not class-level)"

    def setup_assembly(self, data_type: DataType) -> list[str]:
        "Returns the assembly instructions that are run prior to the benchmark, e.g. RVV's vsetvli instruction"
        return []

    def cleanup_assembly(self, data_type: DataType) -> list[str]:
        "Return assembly instructions to execute after the benchmark loop."
        return []

    def memory_registers(self, data_type: DataType, mixed: bool) -> CyclicRegisterSet:
        "Return the registers used by memory instructions."
        return self.bench_registers[data_type]

    def implicit_clobbers(self, data_type: DataType) -> list[str]:
        "Registers written implicitly by benchmark instructions (e.g. idiv's dividend regs); must be declared clobbers"
        return []

    def clobber_registers(self, registers: Iterable[str]) -> list[str]:
        "Returns benchmark register names in the syntax accepted by the compiler's asm clobbers."
        return list(registers)

    def format_iasm_input(self, var: InlineASM.Input) -> str:
        "Formats an inline asm input variable, may vary between ISAs"
        return f"%[{var.asm_name}]"

    def __generate_generic_benchmark(self, asm: InlineASM, func_name: str = "test_function") -> str:
        """Generate a benchmark function with standardized signature.

        All benchmarks use the same signature: void fn(void* read_ptr, void* write_ptr, uint64_t num_reps)
        Arithmetic benchmarks ignore both pointer parameters; memory benchmarks use them.
        """
        func_header = (
            f"static inline __attribute__((always_inline))\nvoid {func_name}"
            f"(void* read_ptr, void* write_ptr, uint64_t num_reps)"
        )
        return f"{func_header} {{\n{asm.format()}}}"

    def _split_loop(self, num_ops: int, max_loop_size: int) -> LoopSplitConfig:
        """Calculate how to split operations into inner/outer loop.

        Args:
            num_ops: Total number of operations to perform.
            max_loop_size: Maximum operations per loop iteration.

        Returns:
            Configuration specifying how to split into inner/outer loops.
        """

        num_iterations = num_ops // max_loop_size
        instance_inner_loop = num_iterations > 1

        if instance_inner_loop:
            inner_repeats = max_loop_size
            outer_repeats = num_ops % max_loop_size
            debug(f"{num_iterations} * {inner_repeats} + {outer_repeats} repeats")
        else:
            inner_repeats = 0
            outer_repeats = num_ops
            debug(f"{outer_repeats} repeats, no inner loop")

        return LoopSplitConfig(
            instance_inner_loop=instance_inner_loop,
            inner_repeats=inner_repeats,
            outer_repeats=outer_repeats,
            num_iterations=num_iterations,
        )

    def _validate_memory_size(
        self,
        params: MemoryBenchmarkParams | MixedBenchmarkParams,
        bytes_per_inst: int,
        num_loads_per_repeat: int,
        num_stores_per_repeat: int,
    ) -> SizeInfo:
        """Validate memory benchmark size and derive working set size.

        Args:
            params: Memory benchmark parameters.
            bytes_per_inst: Bytes transferred per memory instruction.
            insts_per_repeat: Number of memory instructions per repeat.

        Returns:
            SizeInfo with repeats, bytes per repeat, and working set size.
        """

        insts_per_repeat = num_loads_per_repeat + num_stores_per_repeat
        actual_bytes_per_repeat = insts_per_repeat * bytes_per_inst
        repeats = params.size_per_thread.value // actual_bytes_per_repeat
        debug(
            f"_validate_memory_size: size_per_thread={params.size_per_thread.value}"
            f" bytes_per_inst={bytes_per_inst} insts_per_repeat={insts_per_repeat}"
            f" actual_bytes_per_repeat={actual_bytes_per_repeat} repeats={repeats}"
        )
        if repeats < 1:
            raise BenchParamError(
                f"Target size {params.size_per_thread.value} too small for ISA instruction size "
                f"({bytes_per_inst}B x {insts_per_repeat} ops = {actual_bytes_per_repeat}B per repeat)"
            )

        actual_working_set_size = repeats * actual_bytes_per_repeat
        if params.layout_mode == MemoryLayoutMode.single:
            # Single layout: one buffer covers both loads and stores sequentially.
            read_array_size = actual_working_set_size
            write_array_size = 0
        else:
            # Split layout: independent read and write buffers.
            read_array_size = repeats * num_loads_per_repeat * bytes_per_inst
            write_array_size = repeats * num_stores_per_repeat * bytes_per_inst

        truncation = params.size_per_thread.value - actual_working_set_size
        if truncation != 0:
            debug(
                f"size_per_thread={params.size_per_thread.value} truncated to "
                f"actual_working_set={actual_working_set_size} "
                f"(delta={truncation} bytes, "
                f"factor={params.size_per_thread.value / actual_working_set_size:.6f})"
            )

        return SizeInfo(
            repeats=repeats,
            bytes_per_repeat=actual_bytes_per_repeat,
            actual_working_set_size=actual_working_set_size,
            read_array_size=read_array_size,
            write_array_size=write_array_size,
        )

    def _calculate_loop_configuration(
        self,
        params: MemoryBenchmarkParams | MixedBenchmarkParams,
        repeats: int,
        insts_per_repeat: int,
        branch_distance_limit: int,
        bytes_per_inst: int,
        load_format: inst.Memory,
    ) -> LoopConfig:
        """Calculate loop configuration for memory benchmarks.

        Args:
            params: Memory benchmark parameters.
            repeats: Number of repeats to execute per benchmark.
            insts_per_repeat: Number of memory instructions per repeat.
            branch_distance_limit: Max instructions reachable by a branch (from max_branch_insts).
                Distinct from self.instruction_limit, which caps for uOp cache fit.
            bytes_per_inst: Bytes per memory instruction for the ISA.
            load_format: Load instruction format for addressing mode checks.

        Returns:
            LoopConfig with instruction and loop sizing details.
        """

        insts_are_ptr_offset = load_format.type == inst.Memory.AddressingMode.ptr_offset
        if not insts_are_ptr_offset and not self.unroll_loop:
            raise BenchParamError(
                "Memory instructions with no pointer offset require loop unrolling. Enable loop"
                " unrolling by setting the ISA's 'unroll_loop' attribute to True."
            )

        block_size_offsets = self.max_unique_offsets(params.data_type) if insts_are_ptr_offset else 1
        bytes_per_block = block_size_offsets * bytes_per_inst
        if self.unroll_loop:
            # Each block needs block_size_offsets memory instructions plus insts_per_repeat
            # pointer-advance instructions (one per pointer per block boundary).
            insts_per_block = insts_per_repeat * (block_size_offsets + 1)
            blocks_per_loop = branch_distance_limit // insts_per_block
            mem_insts_per_loop = blocks_per_loop * block_size_offsets * insts_per_repeat
        else:
            # Non-unroll: one block per loop iteration (one pointer bump per block).
            # Cap to block_size_offsets so the body never needs a second pointer bump.
            mem_insts_per_loop = min(block_size_offsets, branch_distance_limit)

        mem_insts_per_loop_uncapped = mem_insts_per_loop
        # Also cap to fit the inner loop body within the uOp cache (self.instruction_limit).
        mem_insts_per_loop = min(mem_insts_per_loop, self.instruction_limit // 2)

        max_loop_size = mem_insts_per_loop // insts_per_repeat
        if max_loop_size == 0:
            raise BenchParamError(
                f"Memory instruction configuration results in a loop size of 0 "
                f"(mem_insts_per_loop={mem_insts_per_loop}, insts_per_repeat={insts_per_repeat}). "
                f"Increase max_mem_offset_bytes or reduce the number of loads/stores."
            )
        loop_split = self._split_loop(repeats, max_loop_size)
        debug(
            f"_calculate_loop_configuration: mem_level={params.memory_level_name}"
            f" dtype={params.data_type.name}"
            f" block_size_offsets={block_size_offsets} bytes_per_block={bytes_per_block}"
            f" branch_distance_limit={branch_distance_limit}"
            f" mem_insts_per_loop={mem_insts_per_loop_uncapped}->{mem_insts_per_loop}"
            f" max_loop_size={max_loop_size}"
            f" instance_inner_loop={loop_split.instance_inner_loop}"
            f" num_iterations={loop_split.num_iterations}"
            f" inner_repeats={loop_split.inner_repeats}"
            f" outer_repeats={loop_split.outer_repeats}"
        )

        return LoopConfig(
            block_size_offsets=block_size_offsets,
            bytes_per_block=bytes_per_block,
            mem_insts_per_loop=mem_insts_per_loop,
            max_loop_size=max_loop_size,
            num_iterations=loop_split.num_iterations,
            instance_inner_loop=loop_split.instance_inner_loop,
            inner_repeats=loop_split.inner_repeats,
            outer_repeats=loop_split.outer_repeats,
            loop_instruction_limit=branch_distance_limit,
        )

    def _generate_instruction_stream(
        self,
        params: MemoryBenchmarkParams | MixedBenchmarkParams,
        bench_registers: CyclicRegisterSet,
        load_format: inst.Memory,
        store_format: inst.Memory,
        block_size_offsets: int,
        repeats: int,
        event_schedule: Sequence[MemoryOperation | ArithmeticOperation] | None = None,
        arithmetic_formatter: Callable[[], str] | None = None,
    ) -> list[str]:
        """Generate memory events and optional arithmetic events in one stream."""
        schedule = (
            event_schedule
            if event_schedule is not None
            else [MemoryOperation.ld] * params.num_ld + [MemoryOperation.st] * params.num_st
        )
        hregs = self.helper_registers
        single_layout = params.layout_mode == MemoryLayoutMode.single
        offset_increment = self.offset_increment(params.data_type)
        bytes_per_instruction = self.bytes_per_inst(params.data_type)
        read_pointer = hregs.pointer
        write_pointer = read_pointer if single_layout else hregs.write_pointer
        offset_indices = dict.fromkeys((read_pointer, write_pointer), 0)
        memory_registers = self.memory_registers(params.data_type, event_schedule is not None)
        instructions: list[str] = []

        for _ in range(repeats):
            for event in schedule:
                if event == MemoryOperation.ld:
                    instruction_format = load_format
                    pointer = read_pointer
                elif event == MemoryOperation.st:
                    instruction_format = store_format
                    pointer = write_pointer
                else:
                    if arithmetic_formatter is None:
                        raise BenchParamError("Arithmetic event requires an arithmetic formatter")
                    instructions.append(arithmetic_formatter())
                    continue

                offset_index = offset_indices[pointer]
                instructions.append(
                    instruction_format.fmt(
                        memory_registers,
                        pointer,
                        offset=offset_index * offset_increment,
                    )
                )
                offset_index += 1
                if offset_index == block_size_offsets:
                    offset_indices[pointer] = 0
                    instructions.append(
                        self.control_instructions.add.fmt(
                            pointer,
                            pointer,
                            hregs.pointer_increment,
                        )
                    )
                else:
                    offset_indices[pointer] = offset_index

        for pointer, offset_index in offset_indices.items():
            if offset_index:
                instructions.append(
                    self.control_instructions.add_imm.fmt(
                        pointer,
                        pointer,
                        bytes_per_instruction * offset_index,
                    )
                )
        return instructions

    def ops_per_inst(self, data_type: DataType, op: ArithmeticOperation) -> int:
        """Return the number of operations per arithmetic instruction."""
        return op.ops()

    def plan_mixed(
        self,
        memory_params: MemoryBenchmarkParams,
        operation: ArithmeticOperation,
        arith_mem_ratio: tuple[int, int],
        requested_ai: ArithmeticIntensity,
        point_index: int,
    ) -> MixedBenchmarkParams:
        """Plan a port-balanced mixed block that fits the requested working set."""
        data_type = memory_params.data_type
        memory_instructions = memory_params.num_ld + memory_params.num_st
        arithmetic_ratio, memory_ratio = arith_mem_ratio
        if arithmetic_ratio < 1 or memory_ratio < 1:
            raise BenchParamError("Mixed benchmark requires a positive arithmetic-memory ratio")
        body_budget = min((self.max_branch_insts - 7) // 2, self.instruction_limit // 2)
        ops_per_instruction = self.ops_per_inst(data_type, operation)
        bytes_per_instruction = self.bytes_per_inst(data_type)
        max_patterns = memory_params.size_per_thread.value // (bytes_per_instruction * memory_instructions)
        unit_size = lcm(memory_instructions, memory_ratio)
        unit_pattern_repeats = unit_size // memory_instructions
        unit_memory_instructions = unit_size
        unit_arithmetic_instructions = arithmetic_ratio * unit_size // memory_ratio
        unit_ai = ArithmeticIntensity(
            unit_arithmetic_instructions * ops_per_instruction / (unit_memory_instructions * bytes_per_instruction)
        )
        best: tuple[float, int, int, int, int, ArithmeticIntensity] | None = None
        for balanced_repeats in range(1, body_budget + 1):
            minimum_arithmetic = balanced_repeats * unit_arithmetic_instructions
            minimum_patterns = balanced_repeats * unit_pattern_repeats
            if minimum_patterns > max_patterns:
                break
            if float(requested_ai) < float(unit_ai):
                arithmetic_instructions = minimum_arithmetic
                desired_patterns = round(
                    arithmetic_instructions
                    * ops_per_instruction
                    / (float(requested_ai) * bytes_per_instruction * memory_instructions)
                )
                memory_pattern_repeats = max(minimum_patterns, desired_patterns)
                memory_pattern_repeats = min(
                    memory_pattern_repeats,
                    (body_budget - arithmetic_instructions) // (2 * memory_instructions),
                    max_patterns,
                )
            else:
                memory_pattern_repeats = minimum_patterns
                desired_arithmetic = round(
                    float(requested_ai)
                    * bytes_per_instruction
                    * memory_instructions
                    * memory_pattern_repeats
                    / ops_per_instruction
                )
                arithmetic_instructions = max(minimum_arithmetic, desired_arithmetic)
                arithmetic_instructions = min(
                    arithmetic_instructions,
                    body_budget - 2 * memory_instructions * memory_pattern_repeats,
                )
            if arithmetic_instructions < minimum_arithmetic or memory_pattern_repeats < minimum_patterns:
                continue
            emitted_instructions = arithmetic_instructions + 2 * memory_instructions * memory_pattern_repeats
            transferred_bytes = bytes_per_instruction * memory_instructions * memory_pattern_repeats
            achieved_ai = ArithmeticIntensity(arithmetic_instructions * ops_per_instruction / transferred_bytes)
            candidate = (
                abs(log(float(achieved_ai) / float(requested_ai))),
                -balanced_repeats,
                emitted_instructions,
                memory_pattern_repeats,
                arithmetic_instructions,
                achieved_ai,
            )
            if best is None or candidate[:3] < best[:3]:
                best = candidate
        if best is None:
            raise BenchParamError(f"ISA '{self.name}' cannot generate mixed benchmark for AI {requested_ai}")
        _, _, _, memory_pattern_repeats, arithmetic_instructions, achieved_ai = best
        return MixedBenchmarkParams(
            data_type=data_type,
            thread_affinity=memory_params.thread_affinity,
            load_store_ratio=memory_params.load_store_ratio,
            size_per_thread=memory_params.size_per_thread,
            memory_level_name=memory_params.memory_level_name,
            operation=operation,
            point_index=point_index,
            requested_arithmetic_intensity=requested_ai,
            num_arithmetic_instructions=arithmetic_instructions,
            memory_pattern_repeats=memory_pattern_repeats,
            arith_mem_ratio=arith_mem_ratio,
            achieved_arithmetic_intensity=achieved_ai,
            layout_mode=memory_params.layout_mode,
        )

    @staticmethod
    def _build_mixed_schedule(
        operation: ArithmeticOperation,
        load_store_ratio: Any,
        arith_mem_ratio: tuple[int, int],
        num_arithmetic_instructions: int,
        memory_pattern_repeats: int,
    ) -> list[MemoryOperation | ArithmeticOperation]:
        """Build balanced mixed units followed by one arithmetic or memory remainder."""
        memory_pattern = [MemoryOperation.ld] * load_store_ratio.loads + [MemoryOperation.st] * load_store_ratio.stores
        memory_instructions = len(memory_pattern)
        arithmetic_ratio, memory_ratio = arith_mem_ratio
        unit_size = lcm(memory_instructions, memory_ratio)
        unit_pattern_repeats = unit_size // memory_instructions
        unit_arithmetic_instructions = arithmetic_ratio * unit_size // memory_ratio
        balanced_repeats = min(
            num_arithmetic_instructions // unit_arithmetic_instructions,
            memory_pattern_repeats // unit_pattern_repeats,
        )
        schedule: list[MemoryOperation | ArithmeticOperation] = []
        unit = memory_pattern * unit_pattern_repeats + [operation] * unit_arithmetic_instructions
        schedule.extend(unit * balanced_repeats)
        schedule.extend(memory_pattern * (memory_pattern_repeats - balanced_repeats * unit_pattern_repeats))
        schedule.extend([operation] * (num_arithmetic_instructions - balanced_repeats * unit_arithmetic_instructions))
        return schedule

    def bytes_per_inst(self, data_type: DataType) -> int:
        "Returns the number of bytes per memory instruction"
        return data_type.bytes()

    def max_unique_offsets(self, data_type: DataType) -> int:
        """Returns the maximum number of unique memory offsets for the given data type.
        For example, if the data type is 4 bytes and the maximum memory offset is 64 bytes,
        then the maximum number of unique offsets is 16 (0, 4, 8, ..., 60). This can be
        overridden by ISAs with specific memory instruction limitations, such as ARM SVE
        and how its offsets don't depend on the data type size."""
        return self.max_mem_offset_bytes // self.bytes_per_inst(data_type)

    def offset_increment(self, data_type: DataType) -> int:
        "Returns the offset increment per memory instruction"
        return self.bytes_per_inst(data_type)

    def generate_arithmetic(
        self, params: ArithmeticBenchmarkParams, context: CARMContext
    ) -> MicrobenchmarkFunctionSpec:
        """Generates an arithmetic benchmark from a parameter object.

        Args:
            params: ArithmeticBenchmarkParams instance with benchmark configuration.
            context: CARMContext with architecture and configuration details.

        Returns:
            MicrobenchmarkFunctionSpec with generated code and metadata.

        Example:
            params = ArithmeticBenchmarkParams(
                data_type=DataType.f32,
                operation=ArithmeticOperation.fma,
                num_ops=1000,
                num_threads=1
            )
            spec = isa.generate_arithmetic(params)
        """

        from carm_roofline.test_bench.builder import MicrobenchmarkFunctionSpec

        # Generate function name from ISA, operation, and data type
        func_name = f"{self.name}_arith_{params.operation.name}_{params.data_type.name}_t{params.num_threads}"

        bench_registers = self.bench_registers[params.data_type]
        inst_format = self.bench_instructions.get(params.data_type, params.operation)

        var_num_reps = InlineASM.Input(c_name="num_reps", asm_name="num_reps")

        PRELUDE_INSTRUCTIONS = 5
        max_loop_size = min(
            # Half the branch limit (one half for the loop, other half for out-of-loop insts)
            (self.max_branch_insts - PRELUDE_INSTRUCTIONS) // 2,
            self.instruction_limit // 2,
        )
        ops_per_instruction = self.ops_per_inst(params.data_type, params.operation)
        num_instructions = max(self.minimum_arithmetic_instructions, params.num_ops.value // ops_per_instruction)
        loop_split = self._split_loop(num_instructions, max_loop_size)
        debug(
            f"generate_arithmetic: func={func_name}"
            f" inner_loop={loop_split.instance_inner_loop}"
            f" inner_repeats={loop_split.inner_repeats}"
            f" outer_repeats={loop_split.outer_repeats}"
            f" num_iterations={loop_split.num_iterations}"
        )

        def generate_insts(num: int) -> list[str]:
            return [inst_format.fmt(bench_registers) for _ in range(num)]

        asm = [
            *self.setup_assembly(params.data_type),
            # Load the outer loop iteration count
            self.control_instructions.load_word.fmt(
                self.helper_registers.outer_iterator, self.format_iasm_input(var_num_reps)
            ),
            self.OUTER_LOOP_LABEL + ":",
            # If an inner loop is to be instanced, add inner instructions
            *_add_if(
                loop_split.instance_inner_loop,
                # Load the number of iters, add loop label
                *self.control_instructions.load_imm.fmt(
                    self.helper_registers.inner_iterator, loop_split.num_iterations
                ),
                self.INNER_LOOP_LABEL + ":",
                *generate_insts(loop_split.inner_repeats),
                # Loop control (iterator and pointer operations, branch)
                # TODO: Moving the iter decrement above the instructions should improve performance
                self.control_instructions.sub_imm.fmt(
                    self.helper_registers.inner_iterator, self.helper_registers.inner_iterator, 1
                ),
                self.control_instructions.branch_nz.fmt(self.helper_registers.inner_iterator, self.INNER_LOOP_LABEL),
            ),
            # Outer instructions
            *generate_insts(loop_split.outer_repeats),
            # Outer loop control (decrement iterator, branch)
            # TODO: Also move above the instructions?
            self.control_instructions.sub_imm.fmt(
                self.helper_registers.outer_iterator, self.helper_registers.outer_iterator, 1
            ),
            self.control_instructions.branch_nz.fmt(self.helper_registers.outer_iterator, self.OUTER_LOOP_LABEL),
            *self.cleanup_assembly(params.data_type),
        ]

        # Clobbers: bench registers + implicit clobbers + helper registers used by the outer/inner loop
        clobbers = [
            *self.clobber_registers(bench_registers),
            *self.implicit_clobbers(params.data_type),
            self.helper_registers.outer_iterator,
            self.helper_registers.inner_iterator,
        ]
        iasm = InlineASM(asm, [var_num_reps], clobbers)
        bench_code = self.__generate_generic_benchmark(iasm, func_name=func_name)

        # Extract ISA-specific frequency from context
        frequency = context.architecture.get_frequency_for_isa(self.name)

        return MicrobenchmarkFunctionSpec(
            function_name=func_name,
            body=bench_code,
            read_array_size=Bytes(0),
            write_array_size=Bytes(0),
            frequency=frequency,
            thread_affinity=params.thread_affinity,
            nominal_frequency=context.architecture.nominal_frequency,
            arithmetic_ops=Operations(num_instructions * ops_per_instruction),
            runtime_requirements=self.runtime_requirements,
        )

    def generate_memory(self, params: MemoryBenchmarkParams, context: CARMContext) -> MicrobenchmarkFunctionSpec:
        """Generates a memory benchmark from a parameter object.

        Args:
            params: MemoryBenchmarkParams instance with benchmark configuration.
            context: CARMContext with architecture and configuration details.

        Returns:
            MicrobenchmarkFunctionSpec with generated code and metadata.

        Example:
            params = MemoryBenchmarkParams(
                data_type=DataType.f64,
                num_ld=4,
                num_st=2,
                repeats=256
            )
            spec = isa.generate_memory(params, context)
        """

        from carm_roofline.test_bench.builder import MicrobenchmarkFunctionSpec

        # Calculate actual bytes per instruction for this ISA (accounts for vector width)
        bytes_per_inst = self.bytes_per_inst(params.data_type)
        insts_per_repeat = params.num_ld + params.num_st
        size_info = self._validate_memory_size(params, bytes_per_inst, params.num_ld, params.num_st)

        # Generate function name with actual working set size
        func_name = (
            f"{self.name}_mem_{params.num_ld}ld_{params.num_st}st_"
            f"{params.memory_level_name.lower()}_{size_info.actual_working_set_size}_{params.data_type.name}"
            f"_t{params.num_threads}"
        )
        # Half the branch limit (one half for the loop, other half for out-of-loop insts)
        PRELUDE_INSTRUCTIONS = 7
        # branch_distance_limit: max instructions that can fit in one loop body without
        # violating the ISA's branch encoding range (max_branch_insts).
        # Distinct from self.instruction_limit, which caps for uOp cache fit.
        branch_distance_limit = (self.max_branch_insts - PRELUDE_INSTRUCTIONS) // 2
        # Can we fit all the instructions in one loop iteration?
        if insts_per_repeat > branch_distance_limit:
            raise BenchParamError(
                f"Maximum branch distance 'max_branch_insts' cannot support so many instructions"
                f" ({params.num_ld} loads, {params.num_st} stores). Reduce the number of loads and/or stores."
            )

        ## TODO: Redo notes
        # Instruction generation should be dynamic, such that any ld/st ratio is supported while
        # keeping pointer additions to a minimum. i.e. a pointer addition can be inserted in the
        # middle of a ld/st sequence if needed.
        # The loop size is then only limited by the branch distance, as the base pointer can be
        # updated as needed.
        # Coining "instruction block" as a sequence of instructions between pointer updates.
        # The block size is limited by the maximum memory offset.
        # RVV then becomes easy to represent, as the block size is 1.

        bench_registers = self.bench_registers[params.data_type]
        load_format = self.bench_instructions.get(params.data_type, MemoryOperation.ld)
        store_format = self.bench_instructions.get(params.data_type, MemoryOperation.st)

        loop_config = self._calculate_loop_configuration(
            params=params,
            repeats=size_info.repeats,
            insts_per_repeat=insts_per_repeat,
            branch_distance_limit=branch_distance_limit,
            bytes_per_inst=bytes_per_inst,
            load_format=load_format,
        )
        debug(
            f"generate_memory: func={func_name}"
            f" inner_loop={loop_config.instance_inner_loop}"
            f" inner_repeats={loop_config.inner_repeats}"
            f" outer_repeats={loop_config.outer_repeats}"
            f" num_iterations={loop_config.num_iterations}"
        )

        var_num_reps = InlineASM.Input(c_name="num_reps", asm_name="num_reps")
        var_read_ptr = InlineASM.Input(c_name="read_ptr", asm_name="read_ptr")
        var_write_ptr = InlineASM.Input(c_name="write_ptr", asm_name="write_ptr")

        asm = [
            *self.control_instructions.load_imm.fmt(
                self.helper_registers.pointer_increment, loop_config.bytes_per_block
            ),
            *self.setup_assembly(params.data_type),
            # Load the outer loop iteration count
            self.control_instructions.load_word.fmt(
                self.helper_registers.outer_iterator, self.format_iasm_input(var_num_reps)
            ),
            self.OUTER_LOOP_LABEL + ":",
            # Reload pointer(s) from C variable(s) at start of each outer iteration
            self.control_instructions.load_word.fmt(
                self.helper_registers.pointer, self.format_iasm_input(var_read_ptr)
            ),
            *_add_if(
                params.layout_mode == MemoryLayoutMode.split and params.num_st > 0,
                self.control_instructions.load_word.fmt(
                    self.helper_registers.write_pointer, self.format_iasm_input(var_write_ptr)
                ),
            ),
            # If an inner loop is to be instanced, add inner instructions
            *_add_if(
                loop_config.instance_inner_loop,
                # Load the number of iters, add loop label
                *self.control_instructions.load_imm.fmt(
                    self.helper_registers.inner_iterator, loop_config.num_iterations
                ),
                self.INNER_LOOP_LABEL + ":",
                *self._generate_instruction_stream(
                    params,
                    bench_registers,
                    load_format,
                    store_format,
                    loop_config.block_size_offsets,
                    loop_config.inner_repeats,
                ),
                # Loop control (iterator operation, branch)
                # TODO: Moving the iter decrement above the instructions should improve performance
                self.control_instructions.sub_imm.fmt(
                    self.helper_registers.inner_iterator, self.helper_registers.inner_iterator, 1
                ),
                self.control_instructions.branch_nz.fmt(self.helper_registers.inner_iterator, self.INNER_LOOP_LABEL),
            ),
            # Outer instructions
            *self._generate_instruction_stream(
                params,
                bench_registers,
                load_format,
                store_format,
                loop_config.block_size_offsets,
                loop_config.outer_repeats,
            ),
            # Outer loop control (decrement iterator, branch)
            # TODO: Also move above the instructions?
            self.control_instructions.sub_imm.fmt(
                self.helper_registers.outer_iterator, self.helper_registers.outer_iterator, 1
            ),
            self.control_instructions.branch_nz.fmt(self.helper_registers.outer_iterator, self.OUTER_LOOP_LABEL),
            *self.cleanup_assembly(params.data_type),
        ]
        asm_inputs = [var_num_reps, var_read_ptr]
        helper_clobbers = [
            self.helper_registers.outer_iterator,
            self.helper_registers.inner_iterator,
            self.helper_registers.pointer,
            self.helper_registers.pointer_increment,
        ]
        if params.layout_mode == MemoryLayoutMode.split:
            if params.num_st:
                asm_inputs.append(var_write_ptr)
            helper_clobbers.append(self.helper_registers.write_pointer)
        clobbers = [
            *self.clobber_registers(bench_registers),
            *self.implicit_clobbers(params.data_type),
            *helper_clobbers,
        ]
        iasm = InlineASM(asm, asm_inputs, clobbers)
        bench_code = self.__generate_generic_benchmark(iasm, func_name=func_name)

        # Extract ISA-specific frequency from context
        frequency = context.architecture.get_frequency_for_isa(self.name)

        return MicrobenchmarkFunctionSpec(
            function_name=func_name,
            body=bench_code,
            read_array_size=Bytes(size_info.read_array_size),
            write_array_size=Bytes(size_info.write_array_size),
            frequency=frequency,
            thread_affinity=params.thread_affinity,
            nominal_frequency=context.architecture.nominal_frequency,
            runtime_requirements=self.runtime_requirements,
        )

    def generate_mixed(self, params: MixedBenchmarkParams, context: CARMContext) -> MicrobenchmarkFunctionSpec:
        """Generate a mixed arithmetic and memory microbenchmark."""
        from carm_roofline.test_bench.builder import MicrobenchmarkFunctionSpec

        bytes_per_inst = self.bytes_per_inst(params.data_type)
        size_info = self._validate_memory_size(
            params,
            bytes_per_inst,
            params.num_ld * params.memory_pattern_repeats,
            params.num_st * params.memory_pattern_repeats,
        )
        func_name = (
            f"{self.name}_mixed_{params.operation.name}_{params.data_type.name}_p{params.point_index:03d}_"
            f"{params.num_arithmetic_instructions}a_{params.memory_pattern_repeats}m_"
            f"_ports_{params.arith_mem_ratio[0]}a_{params.arith_mem_ratio[1]}m_"
            f"{params.num_ld}ld_{params.num_st}st_{params.memory_level_name.lower()}_"
            f"{size_info.actual_working_set_size}_t{params.num_threads}"
        )
        branch_distance_limit = (self.max_branch_insts - 7) // 2
        schedule = self._build_mixed_schedule(
            params.operation,
            params.load_store_ratio,
            params.arith_mem_ratio,
            params.num_arithmetic_instructions,
            params.memory_pattern_repeats,
        )
        loop_config = self._calculate_loop_configuration(
            params,
            size_info.repeats,
            len(schedule),
            branch_distance_limit,
            bytes_per_inst,
            self.bench_instructions.get(params.data_type, MemoryOperation.ld),
        )
        bench_registers = self.bench_registers[params.data_type]
        load_format = self.bench_instructions.get(params.data_type, MemoryOperation.ld)
        store_format = self.bench_instructions.get(params.data_type, MemoryOperation.st)
        arithmetic_format = self.bench_instructions.get(params.data_type, params.operation)

        def arithmetic_formatter() -> str:
            return arithmetic_format.fmt(bench_registers)

        def stream(repeats: int) -> list[str]:
            return self._generate_instruction_stream(
                params,
                bench_registers,
                load_format,
                store_format,
                loop_config.block_size_offsets,
                repeats,
                schedule,
                arithmetic_formatter,
            )

        var_num_reps = InlineASM.Input(c_name="num_reps", asm_name="num_reps")
        var_read_ptr = InlineASM.Input(c_name="read_ptr", asm_name="read_ptr")
        var_write_ptr = InlineASM.Input(c_name="write_ptr", asm_name="write_ptr")
        asm = [
            *self.control_instructions.load_imm.fmt(
                self.helper_registers.pointer_increment, loop_config.bytes_per_block
            ),
            *self.setup_assembly(params.data_type),
            self.control_instructions.load_word.fmt(
                self.helper_registers.outer_iterator, self.format_iasm_input(var_num_reps)
            ),
            self.OUTER_LOOP_LABEL + ":",
            self.control_instructions.load_word.fmt(
                self.helper_registers.pointer, self.format_iasm_input(var_read_ptr)
            ),
            *_add_if(
                params.layout_mode == MemoryLayoutMode.split and params.num_st > 0,
                self.control_instructions.load_word.fmt(
                    self.helper_registers.write_pointer, self.format_iasm_input(var_write_ptr)
                ),
            ),
            *_add_if(
                loop_config.instance_inner_loop,
                *self.control_instructions.load_imm.fmt(
                    self.helper_registers.inner_iterator, loop_config.num_iterations
                ),
                self.INNER_LOOP_LABEL + ":",
                *stream(loop_config.inner_repeats),
                self.control_instructions.sub_imm.fmt(
                    self.helper_registers.inner_iterator, self.helper_registers.inner_iterator, 1
                ),
                self.control_instructions.branch_nz.fmt(self.helper_registers.inner_iterator, self.INNER_LOOP_LABEL),
            ),
            *stream(loop_config.outer_repeats),
            self.control_instructions.sub_imm.fmt(
                self.helper_registers.outer_iterator, self.helper_registers.outer_iterator, 1
            ),
            self.control_instructions.branch_nz.fmt(self.helper_registers.outer_iterator, self.OUTER_LOOP_LABEL),
            *self.cleanup_assembly(params.data_type),
        ]
        asm_inputs = [var_num_reps, var_read_ptr]
        helper_clobbers = [
            self.helper_registers.outer_iterator,
            self.helper_registers.inner_iterator,
            self.helper_registers.pointer,
            self.helper_registers.pointer_increment,
        ]
        if params.layout_mode == MemoryLayoutMode.split:
            if params.num_st:
                asm_inputs.append(var_write_ptr)
            helper_clobbers.append(self.helper_registers.write_pointer)
        iasm = InlineASM(
            asm,
            asm_inputs,
            [*self.clobber_registers(bench_registers), *self.implicit_clobbers(params.data_type), *helper_clobbers],
        )
        return MicrobenchmarkFunctionSpec(
            function_name=func_name,
            body=self.__generate_generic_benchmark(iasm, func_name=func_name),
            read_array_size=Bytes(size_info.read_array_size),
            write_array_size=Bytes(size_info.write_array_size),
            frequency=context.architecture.get_frequency_for_isa(self.name),
            thread_affinity=params.thread_affinity,
            nominal_frequency=context.architecture.nominal_frequency,
            runtime_requirements=self.runtime_requirements,
        )
