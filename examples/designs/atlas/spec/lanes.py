"""Arithmetic of the Atlas vector unit, one lane at a time, as MLIR that Merlin builds, checks, and digests."""

NAN = 0x7fc0  # the word of every NaN result

# A pack scale of 2^e saturates in this range, which an E8M0 byte holds as e + 127.
SCALE_EXPONENT_RANGE = (-127, 127)
E8M0_MAX_FINITE = 254

# VFP8PACK takes %x and the biased scale %scale. It rounds the fraction to nearest even, flushes a result below the
# normal E4M3 range and every subnormal or NaN operand to +0, and saturates at the largest finite code.
_PACK = """
  %half = arith.bitcast %x : bf16 to i16
  %bits = arith.extui %half : i16 to i32
  %c0 = arith.constant 7 : i32
  %shifted = arith.shrui %bits, %c0 : i32
  %c1 = arith.constant 255 : i32
  %exponent = arith.andi %shifted, %c1 : i32
  %c2 = arith.constant 127 : i32
  %fraction = arith.andi %bits, %c2 : i32
  %c3 = arith.constant 8 : i32
  %high = arith.shrui %bits, %c3 : i32
  %c4 = arith.constant 128 : i32
  %sign = arith.andi %high, %c4 : i32
  %c5 = arith.constant 128 : i32
  %significand = arith.ori %fraction, %c5 : i32
  %c6 = arith.constant 4 : i32
  %kept = arith.shrui %significand, %c6 : i32
  %c7 = arith.constant 3 : i32
  %dropped = arith.shrui %fraction, %c7 : i32
  %c8 = arith.constant 1 : i32
  %guard = arith.andi %dropped, %c8 : i32
  %c9 = arith.constant 7 : i32
  %sticky = arith.andi %fraction, %c9 : i32
  %c10 = arith.constant 1 : i32
  %odd = arith.andi %kept, %c10 : i32
  %sticky_or_odd = arith.ori %sticky, %odd : i32
  %c11 = arith.constant 0 : i32
  %up = arith.cmpi ne, %sticky_or_odd, %c11 : i32
  %up_bit = arith.extui %up : i1 to i32
  %increment = arith.andi %guard, %up_bit : i32
  %rounded = arith.addi %kept, %increment : i32
  %c12 = arith.constant 16 : i32
  %carries = arith.cmpi eq, %rounded, %c12 : i32
  %carry = arith.extui %carries : i1 to i32
  %c13 = arith.constant 7 : i32
  %mantissa = arith.andi %rounded, %c13 : i32
  %unscaled = arith.subi %exponent, %scale : i32
  %adjusted = arith.addi %unscaled, %carry : i32
  %c14 = arith.constant 7 : i32
  %biased = arith.addi %adjusted, %c14 : i32
  %c15 = arith.constant 3 : i32
  %field = arith.shli %biased, %c15 : i32
  %joined = arith.ori %field, %mantissa : i32
  %c16 = arith.constant 126 : i32
  %clamped = arith.minsi %joined, %c16 : i32
  %c17 = arith.constant 255 : i32
  %special = arith.cmpi eq, %exponent, %c17 : i32
  %c18 = arith.constant 126 : i32
  %magnitude = arith.select %special, %c18, %clamped : i32
  %c19 = arith.constant 0 : i32
  %subnormal = arith.cmpi eq, %exponent, %c19 : i32
  %c20 = arith.constant 0 : i32
  %has_fraction = arith.cmpi ne, %fraction, %c20 : i32
  %nan = arith.andi %special, %has_fraction : i1
  %invalid = arith.ori %subnormal, %nan : i1
  %c21 = arith.constant 255 : i32
  %finite = arith.cmpi ne, %exponent, %c21 : i32
  %c22 = arith.constant -6 : i32
  %small = arith.cmpi slt, %adjusted, %c22 : i32
  %underflow = arith.andi %finite, %small : i1
  %flushed = arith.ori %invalid, %underflow : i1
  %c23 = arith.constant 0 : i32
  %signed = arith.ori %sign, %magnitude : i32
  %code = arith.select %flushed, %c23, %signed : i32
  %byte = arith.trunci %code : i32 to i8
  %result = arith.bitcast %byte : i8 to f8E4M3FN
  func.return %result : f8E4M3FN
}"""

PACK = "func.func @pack(%x: bf16, %scale: i32) -> f8E4M3FN {" + _PACK

PACK_SCALED = f"""func.func @pack_scaled(%x: bf16, %e: i32) -> f8E4M3FN {{
  %low = arith.constant {SCALE_EXPONENT_RANGE[0]} : i32
  %top = arith.constant {SCALE_EXPONENT_RANGE[1]} : i32
  %raised = arith.maxsi %e, %low : i32
  %limited = arith.minsi %raised, %top : i32
  %bias = arith.constant 127 : i32
  %scale = arith.addi %limited, %bias : i32""" + _PACK

# floor(log2 |x|) of a finite nonzero lane. A subnormal has its leading one below bit 7, at bit 31 less the leading zeros.
ABSENT = -1 << 31
PEAK_EXPONENT = f"""func.func @peak_exponent(%x: bf16, %peak: i32) -> i32 {{
  %half = arith.bitcast %x : bf16 to i16
  %bits = arith.extui %half : i16 to i32
  %c0 = arith.constant 32767 : i32
  %magnitude = arith.andi %bits, %c0 : i32
  %c1 = arith.constant 7 : i32
  %field = arith.shrui %magnitude, %c1 : i32
  %c2 = arith.constant -102 : i32
  %zeros = math.ctlz %magnitude : i32
  %leading = arith.subi %c2, %zeros : i32
  %c3 = arith.constant 0 : i32
  %subnormal = arith.cmpi eq, %field, %c3 : i32
  %c4 = arith.constant 127 : i32
  %normal = arith.subi %field, %c4 : i32
  %exponent = arith.select %subnormal, %leading, %normal : i32
  %c5 = arith.constant 255 : i32
  %special = arith.cmpi eq, %field, %c5 : i32
  %c6 = arith.constant 0 : i32
  %zero = arith.cmpi eq, %magnitude, %c6 : i32
  %skipped = arith.ori %special, %zero : i1
  %absent = arith.constant {ABSENT} : i32
  %value = arith.select %skipped, %absent, %exponent : i32
  %result = arith.maxsi %peak, %value : i32
  func.return %result : i32
}}"""


def _truncating(op):
    """VADD_BF16 and VSUB_BF16 compute in f32 and keep bits 31:16."""
    return f"""func.func @{op}(%x: bf16, %y: bf16) -> bf16 {{
  %wide_x = arith.extf %x : bf16 to f32
  %wide_y = arith.extf %y : bf16 to f32
  %value = arith.{op}f %wide_x, %wide_y : f32
  %invalid = arith.cmpf uno, %value, %value : f32
  %bits = arith.bitcast %value : f32 to i32
  %c0 = arith.constant 16 : i32
  %high = arith.shrui %bits, %c0 : i32
  %nan = arith.constant {NAN} : i32
  %word = arith.select %invalid, %nan, %high : i32
  %half = arith.trunci %word : i32 to i16
  %result = arith.bitcast %half : i16 to bf16
  func.return %result : bf16
}}"""


ADD, SUBTRACT = _truncating("add"), _truncating("sub")


def _ordered(bits, key, shift, mask):
    """Flip the low 15 bits of negatives, which orders words as the VPU does. This is its own inverse."""
    return f"""
  %s{key} = arith.shrsi {bits}, {shift} : i16
  %m{key} = arith.andi %s{key}, {mask} : i16
  %k{key} = arith.xori {bits}, %m{key} : i16"""


def _maximum():
    lines = "func.func @maximum(%x: bf16, %y: bf16) -> bf16 {"
    for v in "xy":
        lines += f"""
  %{v}bits = arith.bitcast %{v} : bf16 to i16
  %c{v} = arith.constant 15 : i16
  %s{v} = arith.shrsi %{v}bits, %c{v} : i16
  %n{v} = arith.constant 32767 : i16
  %m{v} = arith.andi %s{v}, %n{v} : i16
  %k{v} = arith.xori %{v}bits, %m{v} : i16"""
    return lines + """
  %larger = arith.cmpi sgt, %kx, %ky : i16
  %result = arith.select %larger, %x, %y : bf16
  func.return %result : bf16
}"""


MAXIMUM = _maximum()


def _arguments(width):
    return ", ".join(f"%x{i}: bf16" for i in range(width))


def row_maximum(width):
    """VREDMAX_ROW_BF16 returns the largest word of a row in the order of VMAX_BF16."""
    lines = f"func.func @row_maximum({_arguments(width)}) -> bf16 {{"
    lines += "\n  %c0 = arith.constant 15 : i16\n  %c1 = arith.constant 32767 : i16"
    for i in range(width):
        lines += f"\n  %b{i} = arith.bitcast %x{i} : bf16 to i16" + _ordered(f"%b{i}", i, "%c0", "%c1")
    peak = "%k0"
    for i in range(1, width):
        lines += f"\n  %p{i} = arith.maxsi {peak}, %k{i} : i16"
        peak = f"%p{i}"
    return lines + _ordered(peak, "peak", "%c0", "%c1") + """
  %result = arith.bitcast %kpeak : i16 to bf16
  func.return %result : bf16
}"""


def row_sum(width):
    """VREDSUM_ROW_BF16 adds a row pairwise in f32 and rounds the total once, to nearest even."""
    lines = f"func.func @row_sum({_arguments(width)}) -> bf16 {{"
    for i in range(width):
        lines += f"\n  %w{i} = arith.extf %x{i} : bf16 to f32"
    level, count = [f"%w{i}" for i in range(width)], 0
    while len(level) > 1:
        pairs, level = list(zip(level[::2], level[1::2])), []
        for a, b in pairs:
            lines += f"\n  %t{count} = arith.addf {a}, {b} : f32"
            level.append(f"%t{count}")
            count += 1
    total, = level
    return lines + f"""
  %invalid = arith.cmpf uno, {total}, {total} : f32
  %word = arith.constant {NAN} : i16
  %nan = arith.bitcast %word : i16 to bf16
  %rounded = arith.truncf {total} : f32 to bf16
  %result = arith.select %invalid, %nan, %rounded : bf16
  func.return %result : bf16
}}"""
