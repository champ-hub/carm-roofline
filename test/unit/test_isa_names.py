from __future__ import annotations

import pytest

from carm_roofline.carm import _create_parser
from carm_roofline.isa import BaseISA

pytestmark = pytest.mark.unit

ALIASES = {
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


@pytest.mark.parametrize("old,new", ALIASES.items())
def test_legacy_isa_names_resolve_to_canonical_names(old: str, new: str) -> None:
    assert BaseISA.exists(old)
    assert BaseISA.from_name(old) is BaseISA.from_name(new)
    assert old not in BaseISA.names()


@pytest.mark.parametrize("command", ["benchmark", "profile"])
@pytest.mark.parametrize("old,new", ALIASES.items())
def test_cli_accepts_legacy_isa_names(command: str, old: str, new: str) -> None:
    args = _create_parser().parse_args([command, "--isa", old])
    assert args.isa == [new]


@pytest.mark.parametrize("command", ["benchmark", "profile"])
def test_cli_help_shows_only_canonical_isa_names(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        _create_parser().parse_args([command, "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for old in ALIASES:
        assert old not in help_text
    for name in BaseISA.names():
        assert name in help_text
