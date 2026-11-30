#!/usr/bin/env python3
"""Static instruction mix of each CUDA kernel, from the compiled SASS (cuobjdump -sass).

Usage: sass_stats.py build/kernel_baseline.o build/kernel_optimized.o

Static counts are instructions in the binary, not instructions executed. They show what the
compiler generated for the same source: IEEE-precise sqrt/division become multi-instruction
sequences with a slow path (extra branches: SSY/SYNC/BRA), fast-math turns them into single
special-function-unit (MUFU) instructions.
"""
import re, subprocess, sys

CATS = {
    "FP32 arithmetic (FADD/FMUL/FFMA)": re.compile(r"^(FADD|FMUL|FFMA)"),
    "special function unit (MUFU)": re.compile(r"^MUFU"),
    "branch / reconvergence (BRA/SSY/SYNC/CAL/RET)": re.compile(r"^(BRA|SSY|SYNC|CAL|RET|BRK|PBK)"),
    "integer / logic": re.compile(r"^(XMAD|IADD|ISCADD|LOP|SHR|SHL|IMNMX|ISETP|BFE|BFI|LEA|IMAD|SEL|I2F|F2I)"),
}

def kernels(obj):
    out = subprocess.run(["cuobjdump", "-sass", obj], capture_output=True, text=True, check=True).stdout
    name, ops = None, []
    for line in out.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            if name: yield name, ops
            name, ops = m.group(1), []
            continue
        m = re.match(r"\s+/\*[0-9a-f]{4}\*/\s+(?:@!?P\d\s+)?([A-Z][A-Z0-9_.]*)", line)
        if m and name and m.group(1) != "NOP":
            ops.append(m.group(1))
    if name: yield name, ops

def short(n):
    m = re.match(r"_Z\d+(\w+?)\d+RenderParams", n)
    return m.group(1) if m else n

rows = [(short(n), ops) for obj in sys.argv[1:] for n, ops in kernels(obj)]
print("Static SASS instruction mix per kernel (sm_61), NOPs excluded\n")
hdr = f"{'category':<48}" + "".join(f"{r[0]:>28}" for r in rows)
print(hdr); print("-" * len(hdr))
print(f"{'total instructions':<48}" + "".join(f"{len(ops):>28}" for _, ops in rows))
for cat, rx in CATS.items():
    print(f"{cat:<48}" + "".join(f"{sum(1 for o in ops if rx.match(o)):>28}" for _, ops in rows))
