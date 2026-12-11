"""Native core classification and benchmark placement data."""

from __future__ import annotations

from dataclasses import dataclass

from carm_roofline.core import UserError

from .memory import CacheAwareThreadAffinity, CoreType, DarwinMemoryTopology, MemoryTopology, MemoryTopologyLike


@dataclass(frozen=True)
class CoreTopology:
    topology: MemoryTopology
    classifications: dict[int, CoreType]

    def physical_counts(self) -> dict[str, int]:
        return {
            kind.value: len(
                {
                    self.topology.cpus[cpu].global_core_key
                    for cpu, value in self.classifications.items()
                    if value == kind
                }
            )
            for kind in CoreType
        }


def detect_core_topology(topology: MemoryTopology | None) -> CoreTopology | None:
    if topology is None:
        return None
    if isinstance(topology, DarwinMemoryTopology):
        classifications = {cpu: kind for kind in CoreType for cpu in topology.core_type_cpu_ids(kind)}
    else:
        from .detect import detect_linux_core_types

        classifications = detect_linux_core_types()
    if not classifications.keys() <= topology.cpus.keys():
        raise UserError("The allowed CPU mask changed during core detection; run the benchmark again")
    return CoreTopology(topology, classifications)


@dataclass(frozen=True)
class CorePlacement:
    core_type: CoreType
    topology: MemoryTopology
    preferred_cpu_ids: frozenset[int]
    allowed_cpu_ids: frozenset[int]
    capacity: int

    def plan_thread_affinity(
        self, n_threads: int, cache_level: int, memory_topology: MemoryTopologyLike
    ) -> CacheAwareThreadAffinity:
        if memory_topology is self.topology:
            return self.topology.plan_core_affinity(
                n_threads, cache_level, self.preferred_cpu_ids, self.allowed_cpu_ids
            )
        configured = memory_topology.plan_thread_affinity(n_threads, cache_level)
        if configured.num_threads != n_threads:
            raise UserError(
                f"The topology config cannot represent {n_threads} benchmark threads with --core-preference"
            )
        level = cache_level
        if level not in self.topology.cache_instances or not any(
            instance & self.allowed_cpu_ids for instance in self.topology.cache_instances[level]
        ):
            level = max(self.topology.available_cache_levels())
        selected = self.topology.select_core_cpu_ids(n_threads, level, self.preferred_cpu_ids, self.allowed_cpu_ids)
        return CacheAwareThreadAffinity(cache_level, selected, configured.cache_bytes_per_level)
