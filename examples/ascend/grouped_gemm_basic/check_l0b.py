"""Bound 16-bit FP16/BF16 L1->L0B destinations in this example's generated Ascend source.

This deliberately checks only one resource/path. It does not prove scheduling,
initialization, other memory scopes, or device correctness. Unknown syntax is
rejected rather than treated as a safe address.
"""

import ast
import re


def _bounds(expression):
    node = ast.parse(expression, mode="eval").body

    def visit(value):
        if isinstance(value, ast.Constant) and type(value.value) is int:
            return value.value, value.value
        if isinstance(value, ast.Name):
            return 0, 2**31 - 1
        if isinstance(value, ast.BinOp):
            a, b = visit(value.left), visit(value.right)
            if isinstance(value.op, ast.Add):
                return a[0] + b[0], a[1] + b[1]
            if isinstance(value.op, ast.Sub):
                return a[0] - b[1], a[1] - b[0]
            if isinstance(value.op, ast.Mult):
                products = [x * y for x in a for y in b]
                return min(products), max(products)
            if isinstance(value.op, ast.BitAnd):
                if a[0] == a[1] and a[0] >= 0:
                    return 0, a[0]
                if b[0] == b[1] and b[0] >= 0:
                    return 0, b[0]
        raise ValueError(f"unsupported L0B offset expression: {expression}")

    return visit(node)


def check_l0b_bounds(source, block_k=128, block_n=128):
    """Return a conservative address report or reject unsafe/unknown code."""
    capacity = 65536
    tile_bytes = block_k * block_n * 2
    declarations = dict(
        re.findall(
            r"__cb__\s+(?:half|bfloat16_t|bf16_t|__bf16|uint8_t)\s*\*\s*(\w+)\s*=\s*\(__cb__\s+(?:half|bfloat16_t|bf16_t|__bf16|uint8_t)\s*\*\)\s*(\d+)\s*;",
            source,
        )
    )
    regions = []
    for line_number, line in enumerate(source.splitlines(), 1):
        if not re.search(r"\basc_copy_l12l0b(?:_transpose)?\(", line):
            continue
        first = line.split(",", 1)[0]
        match = re.search(r"\(__cb__\s+(?:half|bfloat16_t|bf16_t|__bf16)\s*\*\)\s*(\w+)(.*)", first)
        if not match or match.group(1) not in declarations:
            raise ValueError(f"cannot establish L0B base address on line {line_number}")
        name, remainder = match.groups()
        remainder = remainder.strip()
        if remainder.startswith("+"):
            expression = remainder[1:].strip()
            while expression.count(")") > expression.count("(") and expression.endswith(")"):
                expression = expression[:-1].rstrip()
            low, high = _bounds(expression)
        elif not remainder.strip(") "):
            low = high = 0
        else:
            raise ValueError(f"unsupported L0B destination on line {line_number}")
        base = int(declarations[name])
        start, end = base + low * 2, base + high * 2 + tile_bytes
        if start < 0 or end > capacity:
            raise ValueError(f"L0B out of bounds on line {line_number}: [{start}, {end}) bytes exceeds [0, {capacity})")
        regions.append({"line": line_number, "base": name, "min_start_bytes": start, "max_end_bytes": end})
    if not regions:
        raise ValueError("no recognized 16-bit FP16/BF16 L1-to-L0B copies; capacity check is unavailable")
    return {"capacity_bytes": capacity, "tile_bytes": tile_bytes, "regions": regions}
