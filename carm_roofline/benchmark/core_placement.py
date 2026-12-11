"""Resolve an explicit benchmark core preference against native topology."""

from __future__ import annotations

from collections.abc import Sequence

from carm_roofline.architecture import Architecture
from carm_roofline.architecture.core_placement import CorePlacement
from carm_roofline.architecture.memory import CoreType, DarwinMemoryTopology
from carm_roofline.core import UserError
from carm_roofline.output_utils import warn


def resolve_core_placement(
    core_type: CoreType,
    architecture: Architecture,
    thread_counts: Sequence[int],
) -> CorePlacement:
    core_topology = architecture.core_topology
    if core_topology is None:
        raise UserError("--core-preference requires detected native CPU topology")

    topology = core_topology.topology
    classifications = core_topology.classifications
    allowed_cpu_ids = frozenset(classifications)
    preferred_cpu_ids = frozenset(cpu for cpu, kind in classifications.items() if kind == core_type)

    if not preferred_cpu_ids:
        raise UserError(f"No available {core_type.value} cores for --core-preference")

    capacity = len({topology.cpus[cpu].global_core_key for cpu in preferred_cpu_ids})
    total = len(allowed_cpu_ids)
    for count in thread_counts:
        if count > total:
            raise UserError(
                f"Requested {count} benchmark threads, but only {total} logical CPUs are available "
                "with --core-preference"
            )
    for count in dict.fromkeys(thread_counts):
        if count > capacity:
            message = f"Requested {count} benchmark threads exceed the {capacity} available {core_type.value} cores."
            if isinstance(topology, DarwinMemoryTopology):
                message += f" The {count - capacity} excess threads will use background QoS."
            else:
                message += (
                    f" The {count - capacity} excess threads will use other cores first, then available SMT siblings."
                )
            warn(message)
    return CorePlacement(core_type, topology, preferred_cpu_ids, allowed_cpu_ids, capacity)
