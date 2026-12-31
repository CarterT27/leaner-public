"""AVX-512 for build_optimized.py: other bodies for the functions on sixteen words of src/hc.blood.

Each does what its normal body does, but for hash_wide, which is another hash. Any function will do
there, as the table compares the whole key. tests/test_avx512.py compares the others.
"""
import re

from wide_args import in_parentheses

FEATURES = "+aes,+vaes,+crc32"
WORDS, HALF, PAIR = "<16 x i32>", "<8 x i32>", "<2 x i64>"
DECLARATIONS = [
    f"{WORDS} @llvm.x86.avx512.mask.compress.v16i32({WORDS}, {WORDS}, <16 x i1>)",
    f"{HALF} @llvm.x86.avx512.mask.compress.v8i32({HALF}, {HALF}, <8 x i1>)",
    f"{WORDS} @llvm.x86.avx512.mask.expand.v16i32({WORDS}, {WORDS}, <16 x i1>)",
    "<4 x i64> @llvm.x86.aesni.aesenc.256(<4 x i64>, <4 x i64>)",
    f"{PAIR} @llvm.x86.aesni.aesenc({PAIR}, {PAIR})",
    f"{PAIR} @llvm.x86.aesni.aesenclast({PAIR}, {PAIR})",
    "i64 @llvm.x86.sse42.crc32.64.64(i64, i64)",
]


def by_mask(operation, n):
    """Move the words of the vector by the lowest n bits of the mask, with zeros for the rest."""
    v = f"<{n} x i32>"

    def body(result, _packs, words, mask):
        return f"""  %x = load {v}, ptr {words}, align 16
  %t = trunc i64 {mask} to i{n}
  %k = bitcast i{n} %t to <{n} x i1>
  %c = call {v} @llvm.x86.avx512.mask.{operation}.v{n}i32({v} %x, {v} zeroinitializer, <{n} x i1> %k)
  store {v} %c, ptr {result}, align 16
  ret void
"""
    return body


def hash_wide(words, a):
    # Three rounds of AES mix all bytes of the first eight words into the lowest 32 bits, and two
    # those of the next four. The crc32 instruction then adds the number of the expression. It is
    # linear, and with aesenc as the last round some words then lose a bit: see the test.
    return f"""  %x = load <8 x i64>, ptr {words}, align 16
  %low = shufflevector <8 x i64> %x, <8 x i64> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %high = shufflevector <8 x i64> %x, <8 x i64> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %t = call <4 x i64> @llvm.x86.aesni.aesenc.256(<4 x i64> %low, <4 x i64> %high)
  %t0 = shufflevector <4 x i64> %t, <4 x i64> poison, <2 x i32> <i32 0, i32 1>
  %t1 = shufflevector <4 x i64> %t, <4 x i64> poison, <2 x i32> <i32 2, i32 3>
  %r1 = call {PAIR} @llvm.x86.aesni.aesenc({PAIR} %t0, {PAIR} %t1)
  %r2 = call {PAIR} @llvm.x86.aesni.aesenclast({PAIR} %r1, {PAIR} %r1)
  %four = bitcast {PAIR} %r2 to <4 x i32>
  %first = extractelement <4 x i32> %four, i64 0
  %seed = zext i32 %first to i64
  %hash = call i64 @llvm.x86.sse42.crc32.64.64(i64 %seed, i64 {a})
  ret i64 %hash
"""


def same_wide(entry, words):
    return f"""  %x = load {WORDS}, ptr {entry}, align 8
  %y = load {WORDS}, ptr {words}, align 16
  %other = icmp ne {WORDS} %y, %x
  %bits = bitcast <16 x i1> %other to i16
  %first = and i16 %bits, 4095
  %same = icmp eq i16 %first, 0
  ret i1 %same
"""


def put_wide(entry, words, a, val, ty):
    return f"""  %x = load {WORDS}, ptr {words}, align 16
  store {WORDS} %x, ptr {entry}, align 8
  %to_a = getelementptr i8, ptr {entry}, i64 48
  store i64 {a}, ptr %to_a, align 8
  %to_val = getelementptr i8, ptr {entry}, i64 56
  store i32 {val}, ptr %to_val, align 8
  %to_ty = getelementptr i8, ptr {entry}, i64 60
  store i32 {ty}, ptr %to_ty, align 4
  ret i8 0
"""


# The result of each function in LLVM IR, how many parameters it has there, and its body.
BODIES = {
    "pack_words": ("void", 4, by_mask("compress", 8)),
    "pack_wide": ("void", 4, by_mask("compress", 16)),
    "spread_wide": ("void", 4, by_mask("expand", 16)),
    "hash_wide": ("i64", 2, hash_wide),
    "same_wide": ("i1", 2, same_wide),
    "put_wide": ("i8", 5, put_wide),
}


def definition(name):
    return re.compile(rf'^(define [^@\n]*@"blood\$leaner_leaner\.{name}\$\w+"\()([^\n]*)\)([^()\n]*)\{{\n(.*?^\}}\n)',
                      re.DOTALL | re.MULTILINE)


def parameters(text):
    """The names of the parameters in a list."""
    return [p.split()[-1] for p in in_parentheses(text + ")", 0)[0]]


def inline_wide(text):
    """Without AVX-512: have the normal bodies inlined."""
    for name in BODIES:
        text, n = definition(name).subn(
            lambda m: f"{m[1]}{m[2]}){re.sub(r'#[0-9]+', '#9998', m[3])}{{\n{m[4]}", text)
        if n != 1:
            raise ValueError(f"found {n} functions {name}")
    return text + "\nattributes #9998 = { alwaysinline nounwind }\n"


def use_avx512(text, cpu, tune):
    """Replace the bodies, and let LLVM use AVX-512 everywhere but where Blood chose instructions."""
    text, n = re.subn(r'"target-cpu"="x86-64-v3" "tune-cpu"="[^"]*"',
                      f'"target-cpu"="{cpu}" "tune-cpu"="{tune}" "prefer-vector-width"="512" '
                      f'"target-features"="{FEATURES}"', text)
    if not n:
        raise ValueError("found no function compiled for x86-64-v3")
    for name, (result, count, body) in BODIES.items():
        def replaced(m):
            names = parameters(m[2])
            if len(names) != count or not re.search(rf"\b{result} @", m[1]):
                raise ValueError(f"{name} has other parameters or another result than expected")
            if not re.search(rf"^  ret {result}\b", m[4], re.MULTILINE):
                raise ValueError(f"{name} does not return what is expected")
            profile = re.search(r"!guid !\d+", m[3])
            return f"{m[1]}{m[2]}) #9999 {profile[0] if profile else ''} {{\nentry:\n{body(*names)}}}\n"
        text, n = definition(name).subn(replaced, text)
        if n != 1:
            raise ValueError(f"found {n} functions {name}")
    text += (f'\nattributes #9999 = {{ alwaysinline nounwind "target-cpu"="{cpu}" "tune-cpu"="{tune}" '
             f'"prefer-vector-width"="512" "target-features"="{FEATURES}" }}\n')
    for d in DECLARATIONS:
        if f"declare {d}" not in text:
            text += f"declare {d}\n"
    return text
