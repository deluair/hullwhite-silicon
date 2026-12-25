"""Minimal, strict ARM64 + NEON machine-code assembler and standalone Mach-O emitter.

Enforces hardware hygiene invariants at assembly time:
  - Rejects platform-reserved register x18 unconditionally.
  - Strictly distinguishes SP (31 in SP-valid ops) vs XZR/WZR (31 in ZR-valid ops).
  - Emits zero-dylib PIE Mach-O binaries (LC_MAIN + /usr/lib/dyld, empty otool -L,
    empty nm -u) ready for ad-hoc codesigning on Apple Silicon macOS.
"""

from __future__ import annotations

import os
import struct
import subprocess
from pathlib import Path

SP = 31
XZR = 31
WZR = 31
LR = 30
FP = 29

COND = {
    "eq": 0x0,
    "ne": 0x1,
    "cs": 0x2,
    "hs": 0x2,
    "cc": 0x3,
    "lo": 0x3,
    "mi": 0x4,
    "pl": 0x5,
    "vs": 0x6,
    "vc": 0x7,
    "hi": 0x8,
    "ls": 0x9,
    "ge": 0xA,
    "lt": 0xB,
    "gt": 0xC,
    "le": 0xD,
    "al": 0xE,
}


def _chk_gpr(r: int, allow_zr: bool = False, allow_sp: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden register x18 (Apple platform reserved)")
    if 0 <= r <= 30:
        return r
    if r == 31 and (allow_zr or allow_sp):
        return 31
    raise ValueError(f"Invalid GPR {r} (allow_zr={allow_zr}, allow_sp={allow_sp})")


def _chk_vec(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid vector/FP register v{v}")
    return v


class Asm:
    """Two-pass ARM64+NEON assembler with constant pool and PC-relative fixups."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int]] = []
        self.consts: bytearray = bytearray()
        self.const_map: dict[bytes, int] = {}

    def pc(self) -> int:
        return len(self.words) * 4

    def emit(self, word: int) -> None:
        self.words.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = self.pc()

    def const_f64x2(self, a: float, b: float | None = None) -> int:
        if b is None:
            b = a
        raw = struct.pack("<dd", a, b)
        return self._add_const16(raw)

    def const_u64x2(self, a: int, b: int | None = None) -> int:
        if b is None:
            b = a
        raw = struct.pack("<QQ", a & 0xFFFFFFFFFFFFFFFF, b & 0xFFFFFFFFFFFFFFFF)
        return self._add_const16(raw)

    def const_f64x2_pair(self, a: float, b: float) -> int:
        """Emit two contiguous 16-byte duplicated f64x2 constants for ldp_q."""
        raw = struct.pack("<dddd", a, a, b, b)
        off = len(self.consts)
        self.consts.extend(raw)
        return off

    def const_u64x2_pair(self, a: int, b: int) -> int:
        """Emit two contiguous 16-byte duplicated u64x2 constants for ldp_q."""
        m = 0xFFFFFFFFFFFFFFFF
        raw = struct.pack("<QQQQ", a & m, a & m, b & m, b & m)
        off = len(self.consts)
        self.consts.extend(raw)
        return off

    def _add_const16(self, raw: bytes) -> int:
        assert len(raw) == 16
        if raw in self.const_map:
            return self.const_map[raw]
        off = len(self.consts)
        self.consts.extend(raw)
        self.const_map[raw] = off
        return off

    # --- System & Control Flow ---

    def nop(self) -> None:
        self.emit(0xD503201F)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def ret(self, rn: int = LR) -> None:
        rn = _chk_gpr(rn)
        self.emit(0xD65F0000 | (rn << 5))

    def mrs_cntvct(self, rt: int) -> None:
        rt = _chk_gpr(rt)
        # mrs xt, cntvct_el0 (op0=3, op1=3, CRn=14, CRm=0, op2=2)
        self.emit(0xD53BE040 | rt)

    def mrs_cntfrq(self, rt: int) -> None:
        rt = _chk_gpr(rt)
        # mrs xt, cntfrq_el0 (op0=3, op1=3, CRn=14, CRm=0, op2=0)
        self.emit(0xD53BE000 | rt)

    def b(self, target: str) -> None:
        self.fixups.append((len(self.words), "b26", target, 0))
        self.emit(0x14000000)

    def bl(self, target: str) -> None:
        self.fixups.append((len(self.words), "bl26", target, 0))
        self.emit(0x94000000)

    def b_cond(self, cond: str, target: str) -> None:
        c = COND[cond]
        self.fixups.append((len(self.words), "b19", target, c))
        self.emit(0x54000000 | c)

    def cbz(self, rt: int, target: str, is64: bool = True) -> None:
        rt = _chk_gpr(rt)
        sf = 1 if is64 else 0
        self.fixups.append((len(self.words), "cb19", target, (sf << 31) | 0x34000000 | rt))
        self.emit((sf << 31) | 0x34000000 | rt)

    def cbnz(self, rt: int, target: str, is64: bool = True) -> None:
        rt = _chk_gpr(rt)
        sf = 1 if is64 else 0
        self.fixups.append((len(self.words), "cb19", target, (sf << 31) | 0x35000000 | rt))
        self.emit((sf << 31) | 0x35000000 | rt)

    def tbz(self, rt: int, bit: int, target: str) -> None:
        rt = _chk_gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 31
        base = (b5 << 31) | 0x36000000 | (b40 << 19) | rt
        self.fixups.append((len(self.words), "tb14", target, base))
        self.emit(base)

    def tbnz(self, rt: int, bit: int, target: str) -> None:
        rt = _chk_gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 31
        base = (b5 << 31) | 0x37000000 | (b40 << 19) | rt
        self.fixups.append((len(self.words), "tb14", target, base))
        self.emit(base)

    def adr_const_base(self, rd: int) -> None:
        """Load address of __const section into rd via adr (within +/-1 MiB)."""
        rd = _chk_gpr(rd)
        self.fixups.append((len(self.words), "adr_const", "__const__", rd))
        self.emit(0x10000000 | rd)

    # --- Integer Move / Arithmetic / Bitwise ---

    def movz(self, rd: int, imm16: int, shift: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x52800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x72800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movn(self, rd: int, imm16: int, shift: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x12800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        val &= 0xFFFFFFFFFFFFFFFF
        if val == 0:
            self.movz(rd, 0, 0, True)
            return
        chunks = [(val >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for idx, ch in enumerate(chunks):
            if ch != 0:
                if first:
                    self.movz(rd, ch, idx * 16, True)
                    first = False
                else:
                    self.movk(rd, ch, idx * 16, True)

    def mov_reg(self, rd: int, rm: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rm = _chk_gpr(rm, allow_zr=True)
        sf = 1 if is64 else 0
        # orr rd, xzr, rm
        self.emit((sf << 31) | 0x2A0003E0 | (rm << 16) | rd)

    def mov_from_sp(self, rd: int) -> None:
        rd = _chk_gpr(rd)
        self.add_imm(rd, SP, 0)

    def mov_to_sp(self, rn: int) -> None:
        rn = _chk_gpr(rn)
        self.add_imm(SP, rn, 0)

    def add_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False, is64: bool = True) -> None:
        rd = _chk_gpr(rd, allow_sp=True)
        rn = _chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 < 4096
        sf = 1 if is64 else 0
        sh = 1 if shift12 else 0
        self.emit((sf << 31) | 0x11000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def sub_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False, is64: bool = True) -> None:
        rd = _chk_gpr(rd, allow_sp=True)
        rn = _chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 < 4096
        sf = 1 if is64 else 0
        sh = 1 if shift12 else 0
        self.emit((sf << 31) | 0x51000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def subs_imm(self, rd: int, rn: int, imm12: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd, allow_zr=True)
        rn = _chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 < 4096
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x71000000 | (imm12 << 10) | (rn << 5) | rd)

    def cmp_imm(self, rn: int, imm12: int, is64: bool = True) -> None:
        self.subs_imm(XZR, rn, imm12, is64=is64)

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x0B000000 | (rm << 16) | ((lsl & 63) << 10) | (rn << 5) | rd)

    def sub_reg(self, rd: int, rn: int, rm: int, lsl: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x4B000000 | (rm << 16) | ((lsl & 63) << 10) | (rn << 5) | rd)

    def subs_reg(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd, allow_zr=True)
        rn = _chk_gpr(rn, allow_zr=True)
        rm = _chk_gpr(rm, allow_zr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x6B000000 | (rm << 16) | (rn << 5) | rd)

    def cmp_reg(self, rn: int, rm: int, is64: bool = True) -> None:
        self.subs_reg(XZR, rn, rm, is64=is64)

    def neg(self, rd: int, rm: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x4B0003E0 | (rm << 16) | rd)

    def mul(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1B007C00 | (rm << 16) | (rn << 5) | rd)

    def madd(self, rd: int, rn: int, rm: int, ra: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        ra = _chk_gpr(ra, allow_zr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1B000000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def and_reg(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x0A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_reg(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn, allow_zr=True)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x2A000000 | (rm << 16) | (rn << 5) | rd)

    def tst_reg(self, rn: int, rm: int, is64: bool = True) -> None:
        rn = _chk_gpr(rn)
        rm = _chk_gpr(rm)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x6A00001F | (rm << 16) | (rn << 5))

    def lsl_imm(self, rd: int, rn: int, shift: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        if is64:
            assert 1 <= shift <= 63
            immr = (64 - shift) & 63
            imms = 63 - shift
            self.emit(0xD3400000 | (1 << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd)
        else:
            assert 1 <= shift <= 31
            immr = (32 - shift) & 31
            imms = 31 - shift
            self.emit(0x53000000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def lsr_imm(self, rd: int, rn: int, shift: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        if is64:
            assert 0 <= shift <= 63
            self.emit(0xD340FC00 | (1 << 22) | (shift << 16) | (rn << 5) | rd)
        else:
            assert 0 <= shift <= 31
            self.emit(0x53007C00 | (shift << 16) | (rn << 5) | rd)

    def asr_imm(self, rd: int, rn: int, shift: int, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        if is64:
            assert 0 <= shift <= 63
            self.emit(0x9340FC00 | (1 << 22) | (shift << 16) | (rn << 5) | rd)
        else:
            assert 0 <= shift <= 31
            self.emit(0x13007C00 | (shift << 16) | (rn << 5) | rd)

    def sxtw(self, rd: int, rn: int) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn)
        self.emit(0x93407C00 | (rn << 5) | rd)

    def csel(self, rd: int, rn: int, rm: int, cond: str, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        rn = _chk_gpr(rn, allow_zr=True)
        rm = _chk_gpr(rm, allow_zr=True)
        sf = 1 if is64 else 0
        c = COND[cond]
        self.emit((sf << 31) | 0x1A800000 | (rm << 16) | (c << 12) | (rn << 5) | rd)

    # --- GPR Loads / Stores ---

    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt, allow_zr=True)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt, allow_zr=True)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldrb(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert 0 <= off < 4096
        self.emit(0x39400000 | (off << 10) | (rn << 5) | rt)

    def ldrb_reg(self, rt: int, rn: int, rm: int) -> None:
        rt = _chk_gpr(rt)
        rn = _chk_gpr(rn, allow_sp=True)
        rm = _chk_gpr(rm)
        self.emit(0x38606800 | (rm << 16) | (rn << 5) | rt)

    def strb(self, rt: int, rn: int, off: int = 0) -> None:
        rt = _chk_gpr(rt, allow_zr=True)
        rn = _chk_gpr(rn, allow_sp=True)
        assert 0 <= off < 4096
        self.emit(0x39000000 | (off << 10) | (rn << 5) | rt)

    def ldr_x_reg(self, rt: int, rn: int, rm: int, shift3: bool = True) -> None:
        rt = _chk_gpr(rt)
        rn = _chk_gpr(rn, allow_sp=True)
        rm = _chk_gpr(rm)
        s = 1 if shift3 else 0
        self.emit(0xF8606800 | (rm << 16) | (s << 12) | (rn << 5) | rt)

    def stp_x(self, rt1: int, rt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        rt1 = _chk_gpr(rt1, allow_zr=True)
        rt2 = _chk_gpr(rt2, allow_zr=True)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        opc = {"signed": 0xA9000000, "pre": 0xA9800000, "post": 0xA8800000}[mode]
        self.emit(opc | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldp_x(self, rt1: int, rt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        rt1 = _chk_gpr(rt1)
        rt2 = _chk_gpr(rt2)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        opc = {"signed": 0xA9400000, "pre": 0xA9C00000, "post": 0xA8C00000}[mode]
        self.emit(opc | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    # --- Scalar FP64 Loads / Stores / Ops ---

    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | vt)

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | vt)

    def ldur_d(self, vt: int, rn: int, off: int) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert -256 <= off <= 255
        self.emit(0xFC400000 | ((off & 0x1FF) << 12) | (rn << 5) | vt)

    def stur_d(self, vt: int, rn: int, off: int) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert -256 <= off <= 255
        self.emit(0xFC000000 | ((off & 0x1FF) << 12) | (rn << 5) | vt)

    def ldr_d_reg(self, vt: int, rn: int, rm: int, shift3: bool = True) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        rm = _chk_gpr(rm)
        s = 1 if shift3 else 0
        self.emit(0xFC606800 | (rm << 16) | (s << 12) | (rn << 5) | vt)

    def str_d_reg(self, vt: int, rn: int, rm: int, shift3: bool = True) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        rm = _chk_gpr(rm)
        s = 1 if shift3 else 0
        self.emit(0xFC206800 | (rm << 16) | (s << 12) | (rn << 5) | vt)

    def stp_d(self, vt1: int, vt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        vt1 = _chk_vec(vt1)
        vt2 = _chk_vec(vt2)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        opc = {"signed": 0x6D000000, "pre": 0x6D800000, "post": 0x6C800000}[mode]
        self.emit(opc | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def ldp_d(self, vt1: int, vt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        vt1 = _chk_vec(vt1)
        vt2 = _chk_vec(vt2)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        opc = {"signed": 0x6D400000, "pre": 0x6DC00000, "post": 0x6CC00000}[mode]
        self.emit(opc | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def fmov_d_x(self, vd: int, rn: int) -> None:
        vd = _chk_vec(vd)
        rn = _chk_gpr(rn, allow_zr=True)
        self.emit(0x9E670000 | (rn << 5) | vd)

    def fmov_x_d(self, rd: int, vn: int) -> None:
        rd = _chk_gpr(rd)
        vn = _chk_vec(vn)
        self.emit(0x9E660000 | (vn << 5) | rd)

    def fmov_d(self, vd: int, vn: int) -> None:
        vd = _chk_vec(vd)
        vn = _chk_vec(vn)
        self.emit(0x1E604000 | (vn << 5) | vd)

    def scvtf_d_x(self, vd: int, rn: int) -> None:
        vd = _chk_vec(vd)
        rn = _chk_gpr(rn)
        self.emit(0x9E620000 | (rn << 5) | vd)

    def fcvtzs_x_d(self, rd: int, vn: int) -> None:
        rd = _chk_gpr(rd)
        vn = _chk_vec(vn)
        self.emit(0x9E780000 | (vn << 5) | rd)

    def frintp_d(self, vd: int, vn: int) -> None:
        vd = _chk_vec(vd)
        vn = _chk_vec(vn)
        self.emit(0x1E64C000 | (vn << 5) | vd)

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(
            0x1F400000
            | (_chk_vec(vm) << 16)
            | (_chk_vec(va) << 10)
            | (_chk_vec(vn) << 5)
            | _chk_vec(vd)
        )

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        # vd = va - vn * vm
        self.emit(
            0x1F408000
            | (_chk_vec(vm) << 16)
            | (_chk_vec(va) << 10)
            | (_chk_vec(vn) << 5)
            | _chk_vec(vd)
        )

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fabs_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E60C000 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fneg_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E614000 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmax_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E604800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmin_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E605800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (_chk_vec(vn) << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cond: str) -> None:
        c = COND[cond]
        self.emit(
            0x1E600C00
            | (_chk_vec(vm) << 16)
            | (c << 12)
            | (_chk_vec(vn) << 5)
            | _chk_vec(vd)
        )

    # --- NEON 128-bit Q Loads / Stores ---

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | vt)

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) < 4096
        self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | vt)

    def ldur_q(self, vt: int, rn: int, off: int) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert -256 <= off <= 255
        self.emit(0x3CC00000 | ((off & 0x1FF) << 12) | (rn << 5) | vt)

    def stur_q(self, vt: int, rn: int, off: int) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert -256 <= off <= 255
        self.emit(0x3C800000 | ((off & 0x1FF) << 12) | (rn << 5) | vt)

    def ldr_q_post(self, vt: int, rn: int, imm9: int) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert -256 <= imm9 <= 255
        self.emit(0x3CC00400 | ((imm9 & 0x1FF) << 12) | (rn << 5) | vt)

    def str_q_post(self, vt: int, rn: int, imm9: int) -> None:
        vt = _chk_vec(vt)
        rn = _chk_gpr(rn, allow_sp=True)
        assert -256 <= imm9 <= 255
        self.emit(0x3C800400 | ((imm9 & 0x1FF) << 12) | (rn << 5) | vt)

    def ldp_q(self, vt1: int, vt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        vt1 = _chk_vec(vt1)
        vt2 = _chk_vec(vt2)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        opc = {"signed": 0xAD400000, "pre": 0xADC00000, "post": 0xACC00000}[mode]
        self.emit(opc | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_q(self, vt1: int, vt2: int, rn: int, off: int = 0, mode: str = "signed") -> None:
        vt1 = _chk_vec(vt1)
        vt2 = _chk_vec(vt2)
        rn = _chk_gpr(rn, allow_sp=True)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        opc = {"signed": 0xAD000000, "pre": 0xAD800000, "post": 0xAC800000}[mode]
        self.emit(opc | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    # --- NEON .2d / .16b SIMD Ops ---

    def mov_16b(self, vd: int, vn: int) -> None:
        vd = _chk_vec(vd)
        vn = _chk_vec(vn)
        # orr vd.16b, vn.16b, vn.16b
        self.emit(0x4EA01C00 | (vn << 16) | (vn << 5) | vd)

    def movi_2d_zero(self, vd: int) -> None:
        # movi.2d vd, #0 (zero-latency register-rename clear on Apple Silicon)
        self.emit(0x6F00E400 | _chk_vec(vd))

    def dup_2d_lane(self, vd: int, vn: int, lane: int = 0) -> None:
        assert lane in (0, 1)
        imm5 = 0x08 if lane == 0 else 0x18
        self.emit(0x4E000400 | (imm5 << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def dup_2d_gpr(self, vd: int, rn: int) -> None:
        self.emit(0x4E080C00 | (_chk_gpr(rn, allow_zr=True) << 5) | _chk_vec(vd))

    def ins_d_lane(self, vd: int, dst_lane: int, vn: int, src_lane: int) -> None:
        assert dst_lane in (0, 1) and src_lane in (0, 1)
        imm5 = 0x08 if dst_lane == 0 else 0x18
        imm4 = 0x0 if src_lane == 0 else 0x8
        self.emit(0x6E000400 | (imm5 << 16) | (imm4 << 11) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ins_d_gpr(self, vd: int, dst_lane: int, rn: int) -> None:
        assert dst_lane in (0, 1)
        imm5 = 0x08 if dst_lane == 0 else 0x18
        self.emit(0x4E001C00 | (imm5 << 16) | (_chk_gpr(rn, allow_zr=True) << 5) | _chk_vec(vd))

    def umov_x_d(self, rd: int, vn: int, lane: int = 0) -> None:
        assert lane in (0, 1)
        imm5 = 0x08 if lane == 0 else 0x18
        self.emit(0x4E003C00 | (imm5 << 16) | (_chk_vec(vn) << 5) | _chk_gpr(rd))

    def ext_16b(self, vd: int, vn: int, vm: int, byte_idx: int = 8) -> None:
        assert 0 <= byte_idx <= 15
        self.emit(
            0x6E000000
            | (_chk_vec(vm) << 16)
            | (byte_idx << 11)
            | (_chk_vec(vn) << 5)
            | _chk_vec(vd)
        )

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        # vd.2d += vn.2d * vm.2d
        self.emit(0x4E60CC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        # vd.2d -= vn.2d * vm.2d
        self.emit(0x4EE0CC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE1F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fabs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fneg_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0F400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def faddp_d(self, vd: int, vn: int) -> None:
        # Scalar pairwise add: dD = vN.d[0] + vN.d[1]
        self.emit(0x7E70D800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def frintn_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E618800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def frintm_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E619800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def scvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61D800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcvtzs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE1B800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmge_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60E400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmlt_zero_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0E800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def orr_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EA01C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        # vd = (vd & vn) | (~vd & vm)
        self.emit(0x6E601C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def shl_2d_imm(self, vd: int, vn: int, shift: int) -> None:
        assert 0 <= shift <= 63
        immh_immb = 0x40 | shift
        self.emit(0x4F005400 | (immh_immb << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ushr_2d_imm(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        immh_immb = 0x40 | (64 - shift)
        self.emit(0x6F000400 | (immh_immb << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def sshr_2d_imm(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        immh_immb = 0x40 | (64 - shift)
        self.emit(0x4F000400 | (immh_immb << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    # --- Link & Emit Standalone Mach-O Executable ---

    def link_and_emit_macho(self, out_path: Path, text_off: int = 0x1000) -> dict[str, int]:
        """Resolve labels, pack standalone zero-dylib ARM64 Mach-O, and ad-hoc codesign."""
        text_size = len(self.words) * 4
        # Align __const to 64 bytes immediately after __text
        const_off = (text_off + text_size + 63) & ~63
        const_rel_from_text = const_off - text_off
        const_size = len(self.consts)

        # Resolve fixups
        resolved = list(self.words)
        for idx, kind, target, extra in self.fixups:
            here = idx * 4
            if kind == "adr_const":
                delta = const_rel_from_text - here
                assert -(1 << 20) <= delta < (1 << 20), f"adr_const out of range: {delta}"
                immlo = delta & 3
                immhi = (delta >> 2) & 0x7FFFF
                resolved[idx] = 0x10000000 | (immlo << 29) | (immhi << 5) | extra
                continue
            if target not in self.labels:
                raise KeyError(f"Undefined label: {target}")
            delta = self.labels[target] - here
            assert delta % 4 == 0
            imm = delta // 4
            if kind == "b26":
                assert -(1 << 25) <= imm < (1 << 25)
                resolved[idx] = 0x14000000 | (imm & 0x3FFFFFF)
            elif kind == "bl26":
                assert -(1 << 25) <= imm < (1 << 25)
                resolved[idx] = 0x94000000 | (imm & 0x3FFFFFF)
            elif kind == "b19":
                assert -(1 << 18) <= imm < (1 << 18), f"b19 out of range to {target}: {imm}"
                resolved[idx] = 0x54000000 | ((imm & 0x7FFFF) << 5) | extra
            elif kind == "cb19":
                assert -(1 << 18) <= imm < (1 << 18), f"cb19 out of range to {target}: {imm}"
                resolved[idx] = extra | ((imm & 0x7FFFF) << 5)
            elif kind == "tb14":
                assert -(1 << 13) <= imm < (1 << 13), f"tb14 out of range to {target}: {imm}"
                resolved[idx] = extra | ((imm & 0x3FFF) << 5)
            else:
                raise ValueError(f"Unknown fixup kind {kind}")

        code_bytes = struct.pack(f"<{len(resolved)}I", *resolved)
        page = 0x4000
        seg_text_size = max(((const_off + const_size + page - 1) // page) * page, page)

        base_va = 0x100000000
        text_va = base_va + text_off
        const_va = base_va + const_off

        dylinker_name = b"/usr/lib/dyld\x00"
        dylinker_len = (12 + len(dylinker_name) + 7) & ~7

        # 2 sections in __TEXT: __text and __const
        seg_text_cmd_size = 72 + 80 * 2
        cmds = [
            struct.pack(
                "<II16sQQQQIIII",
                0x19, 72, b"__PAGEZERO", 0, base_va, 0, 0, 0, 0, 0, 0,
            ),
            struct.pack(
                "<II16sQQQQIIII",
                0x19, seg_text_cmd_size, b"__TEXT", base_va, seg_text_size, 0, seg_text_size, 5, 5, 2, 0,
            )
            + struct.pack(
                "<16s16sQQIIIIIIII",
                b"__text", b"__TEXT", text_va, text_size, text_off, 2, 0, 0, 0x80000400, 0, 0, 0,
            )
            + struct.pack(
                "<16s16sQQIIIIIIII",
                b"__const", b"__TEXT", const_va, const_size, const_off, 4, 0, 0, 0x0, 0, 0, 0,
            ),
            struct.pack(
                "<II16sQQQQIIII",
                0x19, 72, b"__LINKEDIT", base_va + seg_text_size, page, seg_text_size, 0, 1, 1, 0, 0,
            ),
            struct.pack("<IIIIII", 0x2, 24, seg_text_size, 0, seg_text_size, 0),
            struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0),
            struct.pack("<III", 0xE, dylinker_len, 12) + dylinker_name.ljust(dylinker_len - 12, b"\x00"),
            struct.pack("<IIQQ", 0x80000028, 24, text_off, 0),
        ]
        raw_cmds = b"".join(cmds)
        hdr = struct.pack(
            "<IIIIIIII",
            0xFEEDFACF, 0x0100000C, 0, 2, len(cmds), len(raw_cmds), 0x200085, 0,
        )
        assert len(hdr) + len(raw_cmds) <= text_off

        img = bytearray(seg_text_size)
        img[: len(hdr) + len(raw_cmds)] = hdr + raw_cmds
        img[text_off : text_off + text_size] = code_bytes
        img[const_off : const_off + const_size] = self.consts

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(img)
        os.chmod(out_path, 0o755)
        subprocess.run(["codesign", "-s", "-", "--force", str(out_path)], check=True, capture_output=True)

        return {
            "instructions": len(resolved),
            "text_bytes": text_size,
            "const_bytes": const_size,
            "file_bytes": out_path.stat().st_size,
        }
