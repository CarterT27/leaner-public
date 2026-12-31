#!/usr/bin/env python3
"""Optional: build leaner as one profile-guided unit on Linux x86-64.

    python3 scripts/build_optimized.py -o ./leaner
    python3 scripts/build_optimized.py --train init.ndjson --clang /usr/lib/llvm-23/bin/clang

`blood build --release --opt 3 --lto thin` remains the normal build. This one needs more
tools and a few minutes. The checker then executes about 25% fewer instructions on Lean's
Init. CPU time fell by only 0 to 5% when we measured an earlier version.

It compiles the same sources with the same Blood release. Every trap and stack probe that
Blood emits stays in, and so does every check but these, which the normal build keeps:
  * Where src/hc.blood and src/parser.blood call in_table(slot, n), slot is known to be less than n: it is
    a hash masked with n - 1, a place in an array of fixed size, or an id or a declaration that was compared
    before. LLVM is told that and leaves out the check of the index. See in_table in src/hc.blood.
  * With one thread, the check of an expression's or a node's id is left to the memory protection.
  * With one thread, writes to a table do not look again whether it has memory of its own, nor writes of a
    node whether there is room for one more: Hc.masks_fit asserts both before each attempt.
For the last two see use_one_place and scripts/one_place.c, which is linked in.

The program is not position-independent. Five small functions are replaced by the one instruction that
computes the same: in src/parser.blood gather_bits by PEXT, pick_bytes by PSHUFB, and digit_pairs and
half_digit_pairs by PMADDUBSW; in src/hc.blood pick_words by VPERMD. With --avx512 six more are replaced by AVX-512, see
avx512.py, and fast_parser.c is compiled for it. That binary stops with an illegal instruction on a
processor without AVX-512 VBMI, which Zen 4 and Ice Lake brought. With --auto-isa the script
does that if this machine can run it, and makes the usual binary if not. fast_parser.c, which is linked
in, reads most lines of an export. It writes short names the way Blood 0.0.28 keeps a `str` of less
than 24 bytes, so step 5 also shows that this still fits: the report has names in it. A crash keeps
its message and exit status but prints a shorter backtrace, because the binary has no frame pointers.

 1. Blood makes the normal build. This script stands in for Clang during that build. It
    passes each call on unchanged and keeps the LLVM IR and Blood's own flags.
 2. ld.lld merges the IR of all modules and simplifies it before any inlining.
    This script then gives a few recursive functions another calling convention, and makes
    copies of those that check for an Hc at a fixed address. split_words.py has a value and an
    error, which Blood packs into one word, passed on apart. The build stops if
    check_split_words.py finds that anything else changed.
    fixed_tables.py then has the addresses of six big tables in the instructions of those copies,
    two of them by the segment register gs; check_fixed_tables.py is for that.
 3. Clang builds the merged module with counters. Four binaries of it check the training export: with
    the copies and without, and each of these with scripts/hc2.c and without.
 4. Clang optimises the merged module again with the resulting profile. late_copies.py then has
    cheap values computed again where they are used, instead of kept on the stack. The build
    stops if check_late_copies.py finds that anything else changed. widen_ids.py keeps ids in 64
    bits where they go round a loop, with check_widened_ids.py to find any other change. In scripts/hc2.c,
    which has its own profile, wide_args.py first has functions pass ids with 64 bits;
    check_wide_args.py accepts nothing else. The form of hc2.c for several threads is
    trained apart, by a binary that runs it with one. With --avx512, the form for one thread is trained once
    more as it is with AVX-512, and fast_parser.c has a profile, too.
 5. The normal and the optimized binary must report the same result for that export.

Requirements, tested with Blood 0.0.28 and LLVM 23.1:
  * Python 3.11, Blood, and the C library's development files.
  * Clang, ld.lld, llvm-profdata and Clang's profile runtime, all from one LLVM major
    version. On Debian and Ubuntu: clang-23 lld-23 llvm-23 libclang-rt-23-dev.
    A Lean toolchain has Clang and ld.lld but neither of the other two. To use its Clang,
    pass them with --llvm-profdata and --profile-runtime.
  * GNU objdump, from binutils, to look at what became of some functions in C.
  * A valid export to train on. By default Lean on PATH exports Init (400 MB). Any export
    is safe, because a profile guides only layout, inlining and register allocation. An
    export unlike the real workload gives a slower checker.

The same inputs and tools give nearly the same binary: a few functions that print times or
read the environment and the memory map get slightly different counts in each training run.
Test the result like any other build:
    python3 tests/run_soundness_tests.py --help
    python3 tests/run_arena.py --help
"""
import argparse
import collections
import functools
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

from _ir_check_common import Refused
from avx512 import inline_wide, use_avx512
from check_fixed_tables import check as check_tables
from check_late_copies import check as check_copies
from check_split_words import check as check_words
from check_wide_args import check as check_args
from check_widened_ids import check as check_ids
from fixed_tables import fix_tables
from late_copies import copy_values
from split_words import split_words
from wide_args import in_parentheses, wide_args
from widen_ids import widen_ids

AVX512_CPU = "x86-64-v4"
# No vzeroupper, see TUNING. There it is not only slower: in a function that keeps its caller's registers it would clear
# half of them, and counters bring vectors into those of fast_parser.c. --tune, if given, replaces its -mtune.
FAST_PARSER_WIDE = [f"-march={AVX512_CPU}", "-mavx512vbmi", "-mtune=sapphirerapids", "-mno-vzeroupper"]
# With its profile. Together they save 0.3% of all instructions with the export m2. The other options in TUNING and
# HC2_FLAGS save nothing here or cost up to 0.5%.
FAST_PARSER_TUNING = ["-mllvm", "-enable-ext-tsp-block-placement=true", "-mllvm", "-tail-dup-placement-threshold=8",
                      "-mllvm", "-disable-machine-cse"]
# Counts how often blocks run, and no values: that would need calls where fast_parser.c cannot have any.
FAST_PARSER_COUNTS = ["-mllvm", "-disable-vp"]
# What /proc/cpuinfo calls everything that the options for AVX-512 (these and HC2_WIDE) allow beyond x86-64-v3.
# tests/test_build_isa.py compares this with what Clang says.
AVX512_FLAGS = frozenset(("avx512f avx512bw avx512cd avx512dq avx512vl avx512vbmi avx512_vbmi2 avx512_vpopcntdq "
                          "aes vaes").split())
TUNE = "znver4"
SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent

# Blood's helpers, such as an eight-byte load, reach LLVM as many small operations.
# Folding them first makes them cheap enough to inline and keeps counters out of them.
SIMPLIFY = ("globaldce,function(sroa,early-cse,instcombine<no-verify-fixpoint>,"
            "aggressive-instcombine)")

# Cost-model settings for passes that LLVM runs anyway. Each was measured on two versions
# of the kernel. Drop one if a new Clang rejects it; only speed depends on them.
TUNING = [
    # The first use of a callee-saved register costs a push and a pop on every call, which
    # LLVM counts as free. The unit is 1/16384 of the function's entry count. Saves 0.9%.
    "-mllvm", "-regalloc-csr-first-time-cost=16384",
    # Inline hot calls up to a fixed size instead of weighing cycles saved against code
    # growth (saves 0.4%), and let that size be larger than the 3000 and 250 that are the
    # defaults. The evaluator's functions call each other all the time. Saves 1.6%.
    "-mllvm", "-inline-enable-cost-benefit-analysis=false",
    "-mllvm", "-hot-callsite-threshold=40000",
    "-mllvm", "-inline-threshold=5000",
    # Keep conditional moves instead of making branches of them. Saves 0.4%.
    "-mllvm", "-disable-select-optimize",
    "-mllvm", "-disable-cgp-select2branch",
    # Leave addresses and constants next to their uses instead of moving them out of loops,
    # where they take registers that the big functions don't have. Saves 0.6%.
    "-mllvm", "-disable-machine-licm",
    # No vzeroupper at the end of functions that use 256-bit registers. It keeps old SSE
    # code from slowing down after AVX code, and all code here is AVX. Saves 0.4%.
    "-mllvm", "-x86-use-vzeroupper=false",
    # Do not peel the first iterations off loops. Saves 0.2%.
    "-mllvm", "-unroll-allow-peeling=false",
    # Order the blocks by the ext-TSP model, and copy a block of up to 8 instructions,
    # not 4, to its predecessors when that removes a jump. Saves 0.2%.
    "-mllvm", "-enable-ext-tsp-block-placement=true",
    "-mllvm", "-tail-dup-placement-threshold=8",
    # Be slower to merge the two jumps of a condition with two parts into one, because that
    # computes both parts always. Saves 0.1%.
    "-mllvm", "-x86-br-merging-base-cost=0",
    # Do not make branches of conditional moves in loops. Saves 0.2%.
    "-mllvm", "-x86-cmov-converter=false",
    # Do not clear a register only because an instruction leaves some of its bits as they were,
    # which can make it wait for an earlier one. Saves 0.4%.
    "-mllvm", "-undef-reg-clearance=0",
    "-mllvm", "-partial-reg-update-clearance=0",
    # Compute a value again rather than keep it in a register between blocks. late_copies.py
    # makes copies for that, and this pass would merge them again. Saves 0.5%.
    "-mllvm", "-disable-machine-cse",
    # Copy the end of a function or a loop of up to 12 instructions, not 2, to each jump to it.
    # Saves 0.2%.
    "-mllvm", "-tail-dup-size=12",
]


# Functions of src/hc.blood that call each other recursively. With this convention the
# caller saves the registers it still needs, usually few, instead of the function saving all
# that it uses. That is a pure change of who saves what, but every call has to agree on it.
CALLER_SAVES = ["eval_app", "infer_app", "field", "infer", "sort_and_value",
                "eval_binder", "inst_new"]


def fail(message):
    sys.exit(f"build_optimized: {message}")


def run(cmd, **kwargs):
    cmd = [str(c) for c in cmd]
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)
    if result.returncode:
        fail(f"exit status {result.returncode} from {shlex.join(cmd)}\n{result.stdout[-4000:]}")
    return result.stdout


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def without_lto(flags):
    kept = []
    for flag in flags:
        if flag.startswith("--thinlto-"):
            kept.pop()  # the -Xlinker in front of it
        elif not flag.startswith("-flto"):
            kept.append(flag)
    return kept


BYTE_INSTRUCTIONS = {"pick_bytes": (32, "avx2.pshuf.b", "<32 x i8>"),
                     "digit_pairs": (32, "avx2.pmadd.ub.sw", "<16 x i16>"),
                     "half_digit_pairs": (16, "ssse3.pmadd.ub.sw.128", "<8 x i16>")}


def with_body(text, head, body, declaration=None):
    """Give each function whose first line the pattern finds another body, and declare what that calls."""
    text, n = re.subn(rf"^(define [^\n]*{head}[^\n]*\{{\n).*?^\}}\n", lambda m: m[1] + body, text, flags=re.DOTALL | re.MULTILINE)
    if n and declaration:
        symbol = re.search(r"@[\w.]+\(", declaration)[0]
        if not re.search(rf"^declare [^\n]*{re.escape(symbol)}", text, re.MULTILINE):
            text += f"\ndeclare {declaration}\n"
    return text


def use_byte_instruction(text, name):
    """Give a function in BYTE_INSTRUCTIONS, whose vectors are in memory, the one instruction that does the same."""
    n, op, result = BYTE_INSTRUCTIONS[name]
    vector = f"<{n} x i8>"
    if name == "pick_bytes":
        load, second = f"  %b = load {vector}, ptr %arg_1, align 1\n", "%b"
    else:
        load, second = "", "<" + ", ".join(["i8 10, i8 1"] * (n // 2)) + ">"
    return with_body(text, rf"\.{name}\$\w+\(ptr [^\n]*%__sret, ptr [^\n]*%arg_0[^\n]*\)", f"""  %a = load {vector}, ptr %arg_0, align 1
{load}  %r = tail call {result} @llvm.x86.{op}({vector} %a, {vector} {second})
  store {result} %r, ptr %__sret, align 1
  ret void
}}
""", f"{result} @llvm.x86.{op}({vector}, {vector})")


def use_one_load(text):
    """Let kind_and_flags(e) load its two bytes, which follow each other, at once."""
    def one_load(m):
        first, second = (int(x) for x in re.findall(r"getelementptr inbounds i8, ptr %arg_0, i64 (\d+)", m[2]))
        if second != first + 1:
            fail("the kind and the flags of an expression are not next to each other")
        return f"""{m[1]}  %p = getelementptr inbounds i8, ptr %arg_0, i64 {first}
  %r = load i16, ptr %p, align 1
  ret i16 %r
}}
"""
    head = r'^(define [^\n]*i16 [^\n]*\.kind_and_flags\$\w+\(ptr [^\n]*%arg_0\)[^\n]*\{\n)'
    return re.sub(head + r'(.*?)^\}\n', one_load, text, flags=re.DOTALL | re.MULTILINE)


def use_pext(text):
    """Give the function gather_bits(x, m) the one instruction that does the same."""
    return with_body(text, r"\.gather_bits\$\w+\(i64 [^\n]*%arg_0, i64 [^\n]*%arg_1\)", """  %r = tail call i64 @llvm.x86.bmi.pext.64(i64 %arg_0, i64 %arg_1)
  ret i64 %r
}
""", "i64 @llvm.x86.bmi.pext.64(i64, i64)")


def use_permd(text):
    """Give the function pick_words(v, order) the one instruction that does the same."""
    head = (r"\.pick_words\$\w+\(ptr [^\n]*sret\(\[2 x <4 x i32>\]\)[^\n]*%__sret, "
            r"ptr [^\n]*%arg_0, ptr [^\n]*%arg_1\)")
    return with_body(text, head, """  %v = load <8 x i32>, ptr %arg_0, align 16
  %order = load <8 x i32>, ptr %arg_1, align 16
  %r = tail call <8 x i32> @llvm.x86.avx2.permd(<8 x i32> %v, <8 x i32> %order)
  store <8 x i32> %r, ptr %__sret, align 16
  ret void
}
""", "<8 x i32> @llvm.x86.avx2.permd(<8 x i32>, <8 x i32>)")


def use_table_size(text):
    """Let in_table(slot, n) tell LLVM that slot < n, which makes the check of that index go."""
    return with_body(text, r"i64 [^\n]*\.in_table\$\w+\(i64 [^\n]*%arg_0, i64 [^\n]*%arg_1\)", """  %fits = icmp ult i64 %arg_0, %arg_1
  tail call void @llvm.assume(i1 %fits)
  ret i64 %arg_0
}
""", "void @llvm.assume(i1)")


def load_capacity(text):
    """Let own_memory return the capacity as it is in the Vec, where Vec.cap() may give the length."""
    return with_body(text, r'i64 [^\n]*\.own_memory[\w.$]*"?\(ptr [^\n]*%arg_0\)', """  %at = getelementptr inbounds i8, ptr %arg_0, i64 16
  %capacity = load i64, ptr %at, align 8
  ret i64 %capacity
}
""")


# How many of each the ranges of one_place.c have room for. An id is 4 times the place.
MOST_EXPRS, MOST_NODES = 1 << 30, 1 << 30


def use_scaled_ids(text, index, least):
    """Compute the address of an expression or a node from its id with one operand, as base + 8 * id.

    An id is four times the place, and either has 32 bytes, so the address is base + 32 * index(id),
    where `index` is expr_index or node_index. The two are the same because an id is a multiple of 4: see
    ID_STEP in src/types.blood. The checks that use_one_place made trivial are then made of the
    id: a place is below 2^30 when its id is below 2^32."""
    symbol, body = function(text, index)
    steps = [line.strip() for line in body.split("\n")[1:] if line.startswith("  ")]
    if [re.sub(r"%\d+", "%", x) for x in steps if not x.startswith("br label ")] != ["% = lshr i64 %, 2", "ret i64 %"]:
        fail(f"{index} is not a shift by two bits")
    in_table, _ = function(text, "in_table")
    done = 0

    def one(m):
        nonlocal done
        body = m[0]
        for place, id in re.findall(rf"^  (%\d+) = call fastcc i64 {re.escape(symbol)}\(i64 (%\d+)\)", body, re.MULTILINE):
            # in_table gives back its first argument.
            same = re.findall(rf"^  (%\d+) = call fastcc i64 {re.escape(in_table)}\(i64 {place}, i64 [^\n]*\)", body, re.MULTILINE)
            places = "|".join([place, *same])
            body, n = re.subn(rf"(= getelementptr inbounds) \[32 x i8\], (ptr %?[^\s,]+), i64 (?:{places})(?![\w.])",
                              rf"\1 [8 x i8], \2, i64 {id}", body)
            body = re.sub(rf"= icmp ult i64 {place}, {MOST_EXPRS}$", f"= icmp ult i64 {id}, 4294967296", body, flags=re.MULTILINE)
            done += n
        return body
    text = re.sub(r"^define [^\n]*\{\n.*?^\}\n", one, text, flags=re.DOTALL | re.MULTILINE)
    if done < least:
        fail(f"only {done} addresses with {index} were found")
    print(f"{done} addresses with {index} computed from ids", flush=True)
    return text


def let_callers_save(text):
    """Give the functions in CALLER_SAVES the convention preserve_none in the merged module.

    A caller that does not know about the convention would lose its registers, so stop unless
    the function is internal and each mention of it is the callee of an ordinary call."""
    for name in CALLER_SAVES:
        symbols = set(re.findall(rf'@"blood\$leaner_leaner\.Hc\.{name}\$\w+"', text))
        if len(symbols) != 1:
            fail(f"found {len(symbols)} functions named Hc.{name} instead of one")
        symbol = re.escape(symbols.pop())
        text, defined = re.subn(rf'^(define internal )fastcc (?=[^@\n]*{symbol}\()', r'\1preserve_nonecc ',
                                text, flags=re.MULTILINE)
        text, called = re.subn(rf'^( +(?:%[\w.]+ = )?(?:tail |notail )?call )fastcc (?=[^@\n]*{symbol}\()',
                               r'\1preserve_nonecc ', text, flags=re.MULTILINE)
        mentions = len(re.findall(symbol, text))
        if defined != 1 or not called or defined + called != mentions:
            fail(f"Hc.{name} has {defined} definitions and {called} plain calls, but {mentions} mentions")
    return text


def function(text, name):
    """The symbol and the text of the one function of that name in the merged module."""
    found = re.findall(rf'^define [^@\n]*(@"blood\$leaner_leaner\.{re.escape(name)}\$\w+")\(.*?^\}}\n',
                       text, re.DOTALL | re.MULTILINE)
    if len(found) != 1:
        fail(f"found {len(found)} functions named {name} instead of one")
    at = re.search(rf'^define [^@\n]*{re.escape(found[0])}\(', text, re.MULTILINE).start()
    return found[0], text[at:text.index("\n}\n", at) + 3]


def list_after(line, symbol):
    """The parameters or arguments in the parentheses after the symbol."""
    return in_parentheses(line, line.index(symbol + "(") + len(symbol) + 1)[0]


def set_apart(text):
    """Let set_apart and nodes_apart of src/pages.blood call the functions in one_place.c."""
    text = with_body(text, r"i64 [^\n]*\.set_apart\$\w+\(ptr [^\n]*%arg_0\)", """  call void @leaner_set_apart(ptr %arg_0)
  %at = getelementptr inbounds i8, ptr %arg_0, i64 8
  %n = load i64, ptr %at, align 8
  ret i64 %n
}
""", "void @leaner_set_apart(ptr)")
    text = with_body(text, r"i64 [^\n]*\.nodes_apart\$\w+\(ptr [^\n]*%arg_0, i64 [^\n]*%arg_1\)", """  %done = call i64 @leaner_nodes(ptr %arg_0, i64 %arg_1)
  ret i64 %done
}
""", "i64 @leaner_nodes(ptr, i64)")
    return with_body(text, r"i64 [^\n]*\.(?:atoms|reads|many)_apart\$\w+\(ptr [^\n]*%arg_0\)", """  %done = call i64 @leaner_table(ptr %arg_0)
  ret i64 %done
}
""", "i64 @leaner_table(ptr)")


def use_fast_parser(text):
    """Let read_lines of src/parser.blood call leaner_read_lines in fast_parser.c."""
    names = ["%arg_0_ptr", "%arg_0_len", *(f"%arg_{i}" for i in range(1, 15)), "%arg_15_ptr", "%arg_15_len", "%arg_16", "%arg_17", "%arg_18"]
    kinds = ["ptr", "i64", *["ptr"] * 15, "i64", "i64", "ptr", "ptr"]
    given = ", ".join(rf"{kind} [^\n]*?{name}" for kind, name in zip(kinds, names))
    body = f"""  %n = call zeroext i8 @leaner_read_lines({", ".join(map(" ".join, zip(kinds, names)))})
  %any = icmp ne i8 %n, 0
  ret i1 %any
}}
"""
    return with_body(text, rf"\bi1 [^\n]*\.read_lines\$\w+\({given}\)", body, f"zeroext i8 @leaner_read_lines({', '.join(kinds)})")


def entry_size(text, name):
    """How many bytes an entry of a table has: what frees the buffer of one says so."""
    drop = re.search(rf"^define internal void @__blood_drop_t_Buf_{name}_\w+\(.*?^\}}\n", text, re.DOTALL | re.MULTILINE)
    size = drop and re.search(r'buf_free_sized\$\w+"\(i64 %\d+, i64 %\d+, i64 (\d+)\)', drop[0])
    return int(size[1]) if size else fail(f"cannot tell how large a {name} is")


def fixed_tables(text):
    """Where the tables are in an Hc that one_place.c has places for: four of them and `many`, with
    the size of an entry. The calls that make them empty tell, see atoms_apart in src/pages.blood."""
    found = {}
    for kind, entry in (("atoms", "AtomEnt"), ("reads", "ReadEnt"), ("many", "ManyEnt")):
        asks, body = function(text, f"{kind}_apart")
        if "call i64 @leaner_table(" not in body:
            fail(f"{kind}_apart does not call leaner_table")
        where = set()
        calls = 0
        for m in re.finditer(r'^define [^@\n]*(@"[^"\n]+"|@[\w.$]+)\(.*?^\}\n', text, re.DOTALL | re.MULTILINE):
            for at in re.findall(rf"call [^\n]*{re.escape(asks)}\(ptr[^%\n]*(%\d+)\)", m[0]):
                calls += 1
                where.update(re.findall(rf"^  {at} = getelementptr inbounds nuw i8, ptr %0, i64 (\d+)$", m[0], re.MULTILINE))
        if calls != len(where):
            fail(f"cannot tell which tables {kind}_apart is for")
        found[kind] = sorted((int(at), entry_size(text, entry)) for at in where)
    if len(found["atoms"]) != 3 or len(found["reads"]) != 1 or len(found["many"]) != 1:
        fail(f"found other tables than expected: {found}")
    if found["atoms"][0][1] != 16 or found["reads"][0][1] != 24 or found["many"][0][1] != 64:
        fail(f"the entries of tables have other sizes than one_place.c has room for: {found}")
    return [*found["atoms"], *found["reads"], *found["many"]]


# For scripts/hc2.c, without and with AVX-512.
HC2_FLAGS = ["-O3", "-Wall", "-Wextra", "-Werror", "-fno-pie", "-DHC2_EXPRS=0x70000010ul", "-mno-vzeroupper",
             # See TUNING for what these do. Its others save nothing here. Counted with the export m3, all of them
             # together save 1.6% (AVX2) and 1.1% (AVX-512).
             "-mllvm", "-disable-machine-licm",
             "-mllvm", "-x86-br-merging-base-cost=0",
             "-mllvm", "-disable-select-optimize", "-mllvm", "-disable-cgp-select2branch",
             "-mllvm", "-enable-ext-tsp-block-placement=true", "-mllvm", "-tail-dup-placement-threshold=8"]
# With AVX2 more registers are in use and there are more small blocks, so both limits are higher. With AVX-512 that costs 0.5%.
HC2_NARROW = ["-march=x86-64-v3", "-maes", "-mllvm", "-disable-machine-cse",
              "-mllvm", "-regalloc-csr-first-time-cost=65536", "-mllvm", "-tail-dup-size=12"]
# The rest was counted for AVX-512 only, where it saves 1.7% of all instructions with the exports m2 and m3: a higher limit
# (0.7%), no loop strength reduction, which wants more registers than there are (0.3%), and none of the passes that compute
# a value early to have it ready, as it then waits on the stack (0.4%). Machine CSE does no harm here.
HC2_WIDE = ["-DMEMO_SHIFT=1", "-march=x86-64-v4", "-mavx512vbmi", "-mavx512vbmi2", "-mvaes", "-mavx512vpopcntdq",
            "-mllvm", "-regalloc-csr-first-time-cost=32768", "-mllvm", "-disable-lsr",
            "-mllvm", "-enable-load-pre=false", "-mllvm", "-enable-scalar-pre=false", "-mllvm", "-disable-constant-hoisting"]
# Clang finds the counts of a static function by its name and the path of the file, and says nothing if it
# finds none. With these it stops, as -Werror is on.
HC2_PROFILED = ["-Wbackend-plugin", "-Wprofile-instr-out-of-date", "-mllvm", "-pgo-warn-missing-function"]


# These put a frame where the frames are without asking whether there is room, see frame_fits in hc2.c: that is right
# as long as each takes at least so many bytes of the stack too.
# miss_of is inlined into ev_first and ev_miss, ev_miss can be inlined into ev_let, and ev_miss tail-calls ev_constant / ev_eta.
HC2_FRAMES = ("inst", "infer_app", "infer_both", "infer_new", "ev_miss", "ev_first", "ev_let", "beta_ready", "ev_constant", "ev_eta")
HC2_FRAME_LEAST = 2 * 34


def with_wide_args(work, name):
    """Has wide_args.py change the optimised module `name`.ll, and gives the name of the result. copied_and_widened
    has Clang verify that."""
    old = (work / f"{name}.ll").read_text()
    new, _ = wide_args(old)
    try:
        functions, params = check_args(old, new)
    except Refused as e:
        fail(f"wide_args.py did more than widen parameters: {e}")
    if params < 60:
        fail(f"only {params} parameters to widen were found")
    print(f"{params} parameters of {functions} functions have 64 bits", flush=True)
    (work / f"{name}_args.ll").write_text(new)
    return f"{name}_args"


def copied_and_widened(clang, lld, work, name, functions, least_copies, least_phis):
    """Has late_copies.py, for functions whose name the pattern finds, and widen_ids.py change the optimised module
    `name`.ll, and gives the file with the result, which has passed both checks. Clang verifies what it reads, so
    that each value is still computed before it is used."""
    before, bitcode, after = work / f"{name}.ll", work / f"{name}.bc", work / f"{name}_widened.ll"
    run([clang, "-c", "-emit-llvm", "-Xclang", "-disable-llvm-passes", before, "-o", bitcode])
    report = run([lld, "-r", "--lto-emit-llvm", "--lto-newpm-passes=verify,print<block-freq>",
                  bitcode, "-o", work / f"{name}_unused.bc"])
    (work / f"{name}_block_freq.txt").write_text(report)
    old = before.read_text()
    new, count, skipped = copy_values(old, report, functions)
    if skipped or count < least_copies:
        fail(f"made only {count} copies of values; LLVM's report does not fit {len(skipped)} functions")
    try:
        changed, copies, omitted = check_copies(old, new)
    except Refused as e:
        fail(f"late_copies.py did more than copy values: {e}")
    print(f"{copies} copies of values in {changed} functions, {omitted} instructions left out", flush=True)
    (work / f"{name}_copied.ll").write_text(new)
    wider, _, _ = widen_ids(new)
    try:
        changed, phis, gone = check_ids(new, wider)
    except Refused as e:
        fail(f"widen_ids.py did more than widen ids: {e}")
    if phis < least_phis:
        fail(f"only {phis} ids that go round were found")
    print(f"{phis} phis in {changed} functions have 64 bits, {gone} zero extensions left out", flush=True)
    after.write_text(wider)
    return after


def compile_hc2(clang, work, tune, wide, output, profile=(), threads=False, lld=None):
    """The object of the second engine. Its functions are other ones with AVX-512, so each form needs a profile of its own.
    With `threads` it is the one for several threads, whose functions are the same but for where the tables are.
    With `lld`, for the result, its optimised module is changed like the one of the Blood part, and by wide_args.py
    before that, which saves 0.4% (AVX2) and 0.9% (AVX-512) of all instructions with the export m2."""
    options = [*HC2_FLAGS, *(HC2_WIDE if wide else HC2_NARROW), f"-mtune={tune}", *profile, *(["-DHC2_THREADS"] if threads else []),
               *(HC2_PROFILED if any("-use=" in o for o in profile) else [])]
    source = ROOT / "scripts/hc2.c"
    if wide:
        # Clang would align the stack to 64 bytes in every function that may keep a vector there. The accesses it
        # makes need no alignment then; the check is below.
        ir = work / "hc2.ll"
        run([clang, *options, "-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", source, "-o", ir])
        ir.write_text(re.sub(r"^(attributes #\d+ = \{ )", r'\1"no-realign-stack" ', ir.read_text(), flags=re.MULTILINE))
        source = ir
    if lld:
        name = f"{output.stem}_optimized"
        run([clang, *options, "-S", "-emit-llvm", source, "-o", work / f"{name}.ll"])
        name = with_wide_args(work, name)
        source = copied_and_widened(clang, lld, work, name, ".", 300, 200)
        options = [o for o in options if o not in profile and o not in HC2_PROFILED[:2]] + ["-Xclang", "-disable-llvm-passes"]
    run([clang, *options, "-fstack-usage", "-c", source, "-o", output])
    used = {line.split("\t")[0].rsplit(":", 1)[-1]: int(line.split("\t")[1]) for line in output.with_suffix(".su").read_text().splitlines()}
    for name in HC2_FRAMES:
        # ev_miss may be a part of another function. That then has its array of 384 bytes.
        if used.get(name, 384 if name == "ev_miss" else 0) < HC2_FRAME_LEAST:
            fail(f"{name} in hc2.c takes {used.get(name)} bytes of the stack, less than its frames need")
    if wide:
        code = run(["objdump", "-d", "-Mintel", "--no-show-raw-insn", output])
        if re.search(r"\bvmov(?:dqa|aps|apd|ntdq)\w*\s[^\n]*(?:[yz]mm[^\n]*\[rsp|\[rsp[^\n]*[yz]mm)", code):
            fail("hc2.c has an access to the stack that needs it to be aligned")


# Has the one thread of a training run use the engine that is for several, so that no two threads count at once.
AS_WORKER = r"""
#include <string.h>
typedef struct { const unsigned long *at; unsigned long len, cap; } Words;
unsigned long leaner_hc2_threads(const Words *w, unsigned long arg);
unsigned long leaner_hc2(const Words *w, unsigned long arg) {
    static unsigned long engine;
    unsigned long own[64], what = w->at[0]; /* begin, check, ask, ask for several */
    if ((what > 1 && what != 7) || w->len > 64) return what != 2 || arg;
    memcpy(own, w->at, 8 * w->len);
    own[0] = what == 7 ? 8 : what + 4; /* a range is one of a worker */
    Words v = {own, w->len, w->len};
    if (what) return leaner_hc2_threads(&v, engine);
    engine = leaner_hc2_threads(&v, 1);
    return !engine;
}
"""


def use_hc2(text):
    """Let hc2_call of src/hc2.blood call the second engine, scripts/hc2.c."""
    return with_body(text, r"i64 [^\n]*\.hc2_call\$\w+\(ptr [^\n]*%arg_0, i64 [^\n]*%arg_1\)", """  %said = call i64 @leaner_hc2(ptr %arg_0, i64 %arg_1)
  ret i64 %said
}
""", "i64 @leaner_hc2(ptr, i64)")


def block_texts(body):
    """The blocks of a function by their number."""
    parts = re.split(r"^(\d+):[^\n]*\n", body, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2]))


def fields_loaded(body):
    """The values that are loaded as an i64 from a field of a struct: which struct, and where in it."""
    ats = {v: (p, int(n)) for v, p, n in
           re.findall(r"^  (%\d+) = getelementptr inbounds nuw i8, ptr (\S+), i64 (\d+)$", body, re.MULTILINE)}
    return {v: ats[at] for v, at in re.findall(r"^  (%\d+) = load i64, ptr (%\d+),", body, re.MULTILINE) if at in ats}


def never_zero(text, body):
    """Which capacities the function asserts not to be 0, by where they are in its first parameter."""
    # What load_capacity made of each own_memory. As Blood compiles them, they would not do.
    makes = re.findall(r'^define [^@\n]*(@"[^"\n]*\.own_memory[^"\n]*")\(.*?^\}\n', text, re.DOTALL | re.MULTILINE)
    loads = set(re.findall(r'^define [^@\n]*(@"[^"\n]*\.own_memory[^"\n]*")\([^\n]*%0\)[^\n]*\{\n'
                           r'  (%\d+) = getelementptr inbounds(?: nuw)? i8, ptr %0, i64 16\n'
                           r'  (%\d+) = load i64, ptr \2, align 8[^\n]*\n  ret i64 \3\n\}\n', text, re.MULTILINE))
    if not makes or {m[0] for m in loads} != set(makes):
        fail("a function own_memory does not load the capacity")
    ats = {v: int(n) for v, n in
           re.findall(r"^  (%\d+) = getelementptr inbounds nuw i8, ptr %0, i64 (\d+)$", body, re.MULTILINE)}
    blocks, found = block_texts(body), set()
    for value, at in re.findall(r'^  (%\d+) = call fastcc [^\n]*i64 @"[^"\n]*\.own_memory[^"\n]*"\(ptr[^%\n]*(%\d+)\)',
                                body, re.MULTILINE):
        for bad in re.findall(rf"^  (%\d+) = icmp eq i64 {value}, 0\n  br i1 \1, label %(\d+), label %\d+",
                              body, re.MULTILINE):
            if at in ats and re.match(r"  call void @__blood_trap_assertion_failed\(", blocks[bad[1]]):
                found.add(ats[at] + 16)
    return found


def use_one_place(text):
    """Make copies of the functions that check, for an Hc and an Env at a known address.

    An instruction can have the address of a field in it then, which needs no register. The
    copies are only called if the Hc is at that place (see one_place.c) and the expressions
    have been set apart, and with a copy of the Env, which does not change during a check. In
    them a function is only called in its own copy if it gets this very Hc and Env. So it
    does not matter for correctness which functions are found here.

    The check of an expression's place against the length of the table becomes one against
    2^30, which LLVM can leave out for a place that comes from an id of 32 bits. A larger one than
    there are expressions is the address of a page that cannot be read: one_place.c keeps as many
    addresses as 2^30 expressions need. The same goes for the nodes.

    Two checks at writes go as well, since Hc.masks_fit asserts before each attempt what makes them
    needless: whether a table has memory of its own, for those whose capacity it compares with 0,
    and whether there is room for one more node.

    Returns the text, the options that tell one_place.c the sizes and places, and of these the sizes of an
    ExprNode and a VNode, where the tables of fixed_tables are in an Hc, and where the nodes are."""
    top, body = function(text, "check_single_decl")
    head = body.split("\n", 1)[0]
    params = list_after(head, top)
    # Blood gives the size of what a parameter points to only if the function may write there. So the size
    # of an Env, which check_single_decl only reads, is that of the one that Env.new makes, and which
    # parameter the Env is comes from the source: after the result, in this order.
    if not re.search(r"\bfn check_single_decl\(\s*mut tc: TypeChecker,\s*mut hc: Hc,\s*env: Env,\s*decl_id: u32,\s*"
                     r"cfg: CheckConfig,?\s*\)", (ROOT / "src/check.blood").read_text()):
        fail("check_single_decl in src/check.blood does not have the parameters that were expected")
    made, new = function(text, "Env.new")
    result = list_after(new.split("\n", 1)[0], made)[0]
    sizes = [re.search(r"(?<!_)dereferenceable\((\d+)\)", p) for p in (params[2], result)]
    if len(params) != 6 or not all(sizes) or "sret(" not in result:
        fail("check_single_decl or Env.new does not have the parameters that were expected")
    hc_bytes, env_bytes = (int(m[1]) for m in sizes)

    functions = {}
    for m in re.finditer(r'^define [^@\n]*(@"[^"\n]+"|@[\w.$]+)\(.*?^\}\n', text, re.DOTALL | re.MULTILINE):
        functions[m[1]] = m[0]
    # Which parameters of a function are the Hc and the Env at the known places.
    at_places = {top: {2: "@the_hc", 3: "@the_env"}}

    def fixed(symbol, args):
        """The parameters that get the known places, if one is the Hc: those of the first call from a copy.
        A later call that gives the function anything else there goes to the original."""
        if symbol not in at_places:
            found = {i: a.split()[-1] for i, a in enumerate(args) if a.split()[-1] in ("@the_hc", "@the_env")}
            at_places[symbol] = found if "@the_hc" in found.values() else {}
        return at_places[symbol]

    # Where the length of the expressions is in an Env.
    settle, _ = function(text, "settle_exprs")
    where = set()
    for call in re.finditer(rf"call [^\n]*{re.escape(settle)}\(ptr[^%\n]*(%\d+)\)", text):
        before = text[text.rindex("\ndefine ", 0, call.start()):call.start()]
        where.update(re.findall(rf"^  {call[1]} = getelementptr inbounds nuw i8, ptr %\d+, i64 (\d+)$",
                                before, re.MULTILINE))
    if len(where) != 1:
        fail("cannot tell where an Env has its expressions")
    exprs = int(where.pop())

    # Where the nodes are in an Hc, and which capacities are never 0.
    asks, _ = function(text, "nodes_apart")
    where = set()
    for name in ("nodes_full", "clear"):
        body = function(text, f"Hc.{name}")[1]
        for at in re.findall(rf"call [^\n]*{re.escape(asks)}\(ptr[^%\n]*(%\d+), i64 \d+\)", body):
            where.update(re.findall(rf"^  {at} = getelementptr inbounds nuw i8, ptr %0, i64 (\d+)$", body, re.MULTILINE))
    if len(where) != 1:
        fail("cannot tell where an Hc has its nodes")
    nodes = int(where.pop())
    tables = fixed_tables(text)
    owned = never_zero(text, function(text, "Hc.masks_fit")[1])
    if nodes + 16 not in owned:
        fail("Hc.masks_fit does not assert that the nodes have memory")

    def copied(symbol):
        return symbol[:-1] + '.one"'

    copies, todo, unchecked, unowned, unfilled, based = {}, [top], [0, 0], 0, 0, 0
    while todo:
        symbol = todo.pop()
        if symbol in copies:
            continue
        head, body = functions[symbol].split("\n", 1)
        names = [p.split()[-1] for p in list_after(head, symbol)]
        for i, at in at_places[symbol].items():
            body = re.sub(rf"{re.escape(names[i])}(?![\w.])", at, body)

        loads = fields_loaded(body)
        blocks = block_texts(body)
        once = collections.Counter(re.findall(r"%\d+(?!\w)", body))
        branch = {c: (yes, no) for c, yes, no in
                  re.findall(r"^  br i1 (%\d+), label %(\d+), label %(\d+)", body, re.MULTILINE)}
        lengths = [("@the_env", exprs + 8), ("@the_hc", nodes + 8)]

        def simpler(m):
            """A compare without the length or the capacity, if it is one of the checks."""
            nonlocal unowned, unfilled
            c, op, left, right = m.groups()
            if c not in branch or once[c] != 2:
                return m[0]
            yes, no = (blocks[b] for b in branch[c])
            # An index against the length of the expressions or nodes, or else a trap.
            index, length = (left, right) if op == "ult" else (right, left)
            if op in ("ult", "ugt") and loads.get(length) in lengths and "  call void @__blood_trap_bounds(" in no:
                table = lengths.index(loads[length])
                unchecked[table] += 1
                return f"  {c} = icmp ult i64 {index}, {(MOST_EXPRS, MOST_NODES)[table]}"
            # The capacity of a table that has memory: is it 0?
            at, capacity = loads.get(left, ("", 0))
            if op == "eq" and right == "0" and at == "@the_hc" and capacity in owned and "@__blood_buf_cow_t_" in yes:
                unowned += 1
                return f"  {c} = icmp ne i64 0, 0"
            # The number of nodes against their capacity, or else the buffer grows.
            if (op == "ult" and loads.get(left) == ("@the_hc", nodes + 8) and loads.get(right) == ("@the_hc", nodes + 16)
                    and "std.rt.buf_grow_val_aligned$" in no and ".Hc.nodes_full$" not in symbol):
                unfilled += 1
                return f"  {c} = icmp eq i64 0, 0"
            return m[0]
        body = re.sub(r"^  (%\d+) = icmp (?:samesign )?(ult|ugt|eq) i64 (%\d+), (%\d+|0)$", simpler, body, flags=re.MULTILINE)

        # They are at a known address, too.
        for at in re.findall(rf"^  (%\d+) = getelementptr inbounds nuw i8, ptr @the_env, i64 {exprs}$", body, re.MULTILINE):
            for v in re.findall(rf"^  (%\d+) = load ptr, ptr {at},", body, re.MULTILINE):
                body = re.sub(rf"^  {v} = load ptr,[^\n]*$", f"  {v} = getelementptr i8, ptr @leaner_exprs, i64 0", body, flags=re.MULTILINE)
                based += 1

        lines = body.split("\n")
        for i, line in enumerate(lines):
            m = re.match(r'  (?:%\d+ = )?(?:tail |notail )?call [^@\n]*(@"[^"]+")\(', line)
            if not m or m[1] not in functions:
                continue
            args = list_after(line, m[1])
            need = fixed(m[1], args)
            if need and all(args[k].split()[-1] == at for k, at in need.items()):
                lines[i] = line.replace(m[1] + "(", copied(m[1]) + "(", 1)
                todo.append(m[1])
        head = head.replace(symbol + "(", copied(symbol) + "(", 1)
        head = re.sub(r" comdat(\(\$[^)]*\))?| !guid !\d+", "", head)
        copies[symbol] = head + "\n" + "\n".join(lines) + "\n"
    if min(unchecked) < 100 or unowned < 50 or unfilled < 5 or based < 100:
        fail(f"found only {unchecked} checks of ids, {unowned} of whose memory it is, {unfilled} for room "
             f"and {based} loads of where the expressions are")

    # The choice between the two, in place of the call in InOrder.check.
    head = functions[top].split("\n", 1)[0]
    choice = top[:-1] + '.choose"'
    names = [p.split()[-1] for p in params]
    kinds = [p.split()[0] + (" " + m[0] if (m := re.search(r"sret\(%\w+\)", p)) else "") for p in params]
    hc, env = names[2:4]

    def call(symbol, args):
        return f"  call fastcc void {symbol}(" + ", ".join(f"{k} {a}" for k, a in zip(kinds, args)) + ")\n  ret void\n"
    chooser = re.sub(r" !guid !\d+", "", head.replace(top + "(", choice + "(", 1)) + f"""
start:
  %here = icmp eq ptr {hc}, @the_hc
  %exprs.at = getelementptr inbounds i8, ptr {env}, i64 {exprs}
  %exprs = load ptr, ptr %exprs.at, align 8
  %apart = load ptr, ptr @the_exprs, align 8
  %same = icmp eq ptr %exprs, %apart
  %len.at = getelementptr inbounds i8, ptr {env}, i64 {exprs + 8}
  %len = load i64, ptr %len.at, align 8
  %apart.len = load i64, ptr @the_exprs_len, align 8
  %same.len = icmp eq i64 %len, %apart.len
  %settled = and i1 %same, %same.len
  %yes = and i1 %here, %settled
  br i1 %yes, label %look, label %any

look:
  %ready = call i64 @leaner_ready(ptr {hc})
  %all = icmp eq i64 %ready, 1
  br i1 %all, label %one, label %any

one:
  call void @llvm.memcpy.p0.p0.i64(ptr align 64 @the_env, ptr align 8 {env}, i64 {env_bytes}, i1 false)
{call(copied(top), [*names[:2], "@the_hc", "@the_env", *names[4:]])}
any:
{call(top, names)}}}
"""
    # A copy comes right before its original, because LLVM inlines by the order of functions.
    text = re.sub(r'^define [^@\n]*(@"[^"\n]+")\(', lambda m: copies.get(m[1], "") + m[0], text, flags=re.MULTILINE)
    check, old = function(text, "InOrder.check")
    if old.count(top + "(") != 1:
        fail("InOrder.check does not call check_single_decl once")
    text = text.replace(old, old.replace(top + "(", choice + "("), 1)

    # The Hc goes to its place when it is made, and back before it is freed.
    make, _ = function(text, "fast_engine")
    _, old = function(text, "InOrder.new")
    new, n = re.subn(rf"^  (%\d+) = (call fastcc {{ i64, i64, i64 }} {re.escape(make)}\([^\n]*\))$", r"""  %made = \2
  %made.at = extractvalue { i64, i64, i64 } %made, 0
  %made.len = extractvalue { i64, i64, i64 } %made, 1
  %placed = call i64 @leaner_place(i64 %made.at, i64 %made.len)
  \1 = insertvalue { i64, i64, i64 } %made, i64 %placed, 0""", old, flags=re.MULTILINE)
    text = text.replace(old, new, 1)
    text, freed = re.subn(r"^(define internal void @__blood_drop_t_Vec_Hc_\w+\(ptr [^\n]*%0\)[^\n]*\{\n)",
                          r"\1  call void @leaner_take_back(ptr %0)\n", text, flags=re.MULTILINE)
    if n != 1 or freed != 1:
        fail("cannot find where the Hc is made and where it is freed")

    if not re.search(r"^declare void @llvm\.memcpy\.p0\.p0\.i64\(", text, re.MULTILINE):
        fail("the module has no declaration of memcpy")
    sizes = entry_size(text, "ExprNode"), entry_size(text, "VNode")
    at = text.index("\ndefine ")
    text = f"""{text[:at]}
@the_hc = dso_local global [{hc_bytes} x i8] zeroinitializer, align 64
@the_env = internal global [{env_bytes} x i8] zeroinitializer, align 64
@the_exprs = external dso_local global ptr, align 8
@leaner_exprs = external dso_local global [0 x i8], align 16
@the_exprs_len = external dso_local global i64, align 8
declare i64 @leaner_place(i64, i64)
declare i64 @leaner_ready(ptr)
declare void @leaner_take_back(ptr)
{text[at:]}
{chooser}"""
    print(f"{len(copies)} functions copied, checks of {unchecked[0]} expressions and {unchecked[1]} nodes left to the "
          f"memory, {unowned} of whose memory it is and {unfilled} for room left out, {based} loads of where the expressions are", flush=True)
    options = [f"-DHC_BYTES={hc_bytes}", f"-DEXPR_BYTES={sizes[0]}ul", f"-DNODE_BYTES={sizes[1]}ul",
               f"-DNODES_AT={nodes}", "-DTABLES_AT=" + ",".join(f"{{{at},{bytes}}}" for at, bytes in tables)]
    return text, options, sizes, [at for at, _ in tables], nodes


# What stand_in changes in the IR of a module, in this order: the name of the file that says that it was done in some
# module, the function that does it, and what is missing if it was done in none. load_capacity needs no such file, as
# never_zero looks at each own_memory.
EDITS = [
    ("pext", use_pext, "gather_bits function to replace by the PEXT instruction"),
    *((name, functools.partial(use_byte_instruction, name=name), f"{name} function to replace by one instruction")
      for name in BYTE_INSTRUCTIONS),
    ("kind_and_flags", use_one_load, "kind_and_flags function to replace by one instruction"),
    ("in_table", use_table_size, "in_table function that says how large a table is"),
    (None, load_capacity, None),
    ("set_apart", set_apart, "set_apart function that sets the expressions apart"),
    ("fast_parser", use_fast_parser, "read_lines function that can call leaner_read_lines"),
    ("hc2", use_hc2, "hc2_call function that calls the second engine"),
    ("permd", use_permd, "pick_words function to replace by the VPERMD instruction"),
]


def stand_in(work, clang, tune, args):
    """Run Clang for Blood, then keep the IR of a compilation or the inputs of a link."""
    status = subprocess.run([clang, *args]).returncode
    if status or "-o" not in args:
        return status
    at = args.index("-o")
    output, rest = args[at + 1], without_lto(args[:at] + args[at + 2:])
    if "-c" in rest:
        source = rest.pop()
        flags = [a for a in rest if a not in ("-c", "--")]
        # Name the IR after its object, which is what the link refers to.
        key = digest(output)
        text = Path(source).read_text()
        text = text.replace('"frame-pointer"="non-leaf"', '"frame-pointer"="none"')
        text = re.sub(r'("target-cpu"="[^"]*")', rf'\1 "tune-cpu"="{tune}"', text)
        for marker, change, _ in EDITS:
            before, text = text, change(text)
            if marker and text != before:
                (work / marker).touch()
        edited = work / f"{key}.{os.getpid()}.ll"
        edited.write_text(text)
        run([clang, *flags, "-c", "-emit-llvm", "-Xclang", "-disable-llvm-passes",
             "-o", work / f"{key}.bc", edited])
        edited.unlink()
        (work / f"{key}.json").write_text(json.dumps(flags))
    else:
        objects = [o for a in rest if a[0] == "@" for o in shlex.split(Path(a[1:]).read_text())]
        flags = [a for a in rest if a[0] != "@"]
        keys = [digest(o) for o in objects]
        # Blood writes a marker object itself, which is gone after the link. It has no IR, so it is kept
        # and named with the flags of every link; build() refuses one that has code, which no edit here would reach.
        ready = [k for k in keys if not (work / f"{k}.json").exists()]
        for key, o in zip(keys, objects):
            if key in ready:
                shutil.copy(o, work / f"{key}.o")
        (work / "link.json").write_text(json.dumps(
            [[k for k in keys if k not in ready], flags + [str(work / f"{k}.o") for k in ready]]))
    return status


def check(binary, export, emulator=(), **env):
    """Exit status and report of a complete check, without the timing lines."""
    result = subprocess.run([*emulator, binary, "check", export, "--allow-all-axioms"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, **env})
    lines = [s for s in result.stdout.splitlines() if not re.search("parse: |throughput: ", s)]
    return result.returncode, lines


def processor_flags(cpuinfo=Path("/proc/cpuinfo")):
    """The features that every processor here has. The kernel leaves out what it does not let programs use."""
    lines = re.findall(r"^flags\s*:(.*)", cpuinfo.read_text(), re.MULTILINE)
    return set.intersection(*(set(line.split()) for line in lines)) if lines else set()


def use_wide(args, flags):
    """Whether to build for AVX-512 on a machine with these features."""
    missing = sorted(AVX512_FLAGS - flags)
    if args.auto_isa:
        print(f"Building for AVX2: this machine has no {', '.join(missing)}" if missing else "Building for AVX-512, which this machine has",
              flush=True)
        return not missing
    if args.avx512 and missing and not args.emulator:
        fail(f"this processor cannot run the result to test it, without {', '.join(missing)}; see --emulator")
    return args.avx512


def program(name):
    """The absolute path of a program, or None. Blood runs elsewhere. A link stays one: Clang goes by its own name."""
    found = shutil.which(name)
    return found and os.path.abspath(found)


def parser_options(tune):
    """For fast_parser.c with AVX-512. The last -mtune counts."""
    return [*FAST_PARSER_WIDE, *([f"-mtune={tune}"] if tune else [])]


def given_exports(paths):
    for path in paths:
        if not path.is_file():
            fail(f"there is no export {path}")
    return [path.resolve() for path in paths]


def check_output(path):
    """Stop now if the result cannot be written there, and not after the whole build."""
    try:
        if path.exists():
            path.open("r+b").close()
        else:
            tempfile.TemporaryFile(dir=path.parent).close()
    except OSError as e:
        fail(f"cannot write {path}: {e.strerror}; use another --output")


def build(args, work):
    def tool(name):
        return program(run([clang, f"-print-prog-name={name}"]).strip())

    check_output(args.output)
    exports, exports_second = given_exports(args.train), given_exports(args.train_second)
    if exports_second and not args.avx512:
        print("Not using --train-second, which is for a build with AVX-512", flush=True)
    clang = program(args.clang) or fail(f"cannot find {args.clang}; use --clang")
    blood = program(args.blood) or fail(f"cannot find {args.blood}; use --blood")
    program("objdump") or fail("cannot find objdump, which is in binutils")
    tune = args.tune or TUNE
    lld = tool("ld.lld") or fail("ld.lld must be next to Clang or on PATH")
    profdata = args.llvm_profdata or tool("llvm-profdata") or fail(
        "llvm-profdata must be next to Clang or on PATH; or use --llvm-profdata")
    runtime = ["-fprofile-generate"]
    if args.profile_runtime:
        runtime = [args.profile_runtime.resolve(strict=True), "-Wl,-u,__llvm_profile_runtime"]
    (work / "probe.c").write_text("int main(void) { return 0; }\n")
    if subprocess.run([clang, "-fuse-ld=lld", *runtime, work / "probe.c", "-o", work / "probe"]).returncode:
        fail("Clang cannot link a program with counters; it may need --profile-runtime")

    if not exports:
        lean = shutil.which("lean") or fail("give an export with --train, or put lean on PATH")
        print("Exporting Init...", flush=True)
        exports = [work / "init.ndjson"]
        with exports[0].open("wb") as f:
            if subprocess.run([lean, "--run", ROOT / "benchmarks/ExportInit.lean"], stdout=f).returncode:
                fail("cannot export Init; use the Lean version from README.md, or give an export with --train")

    print("Building with Blood...", flush=True)
    wrapper = work / "clang"
    wrapper.write_text("#!/bin/sh\nexec " + shlex.join(
        [sys.executable, str(SCRIPT), "--stand-in", str(work), clang, tune]) + ' "$@"\n')
    wrapper.chmod(0o755)
    normal = work / "normal"
    env = {**os.environ, "BLOOD_CC": str(wrapper), "BLOOD_OBJ_CACHE": "0",
           "PATH": str(Path(lld).parent) + os.pathsep + os.environ["PATH"]}
    run([blood, "build", "--release", "--opt", "3", "--lto", "thin", "-o", normal, "--db", work / "db"],
        cwd=ROOT, env=env)
    try:
        objects, link = json.loads((work / "link.json").read_text())
        flags = [json.loads((work / f"{o}.json").read_text()) for o in objects]
    except FileNotFoundError as e:
        fail(f"this Blood release does not build the way this script expects: no {e.filename}")
    for o in link:
        if o.endswith(".o") and re.search(r"\bCODE\b", run(["objdump", "-h", o])):
            fail("this Blood release links code that it did not compile through Clang")
    # With Blood's -O3 the merge below would run the whole LTO pipeline and inline before any edit here.
    link = [f for f in link if not re.fullmatch(r"-O\w", f)]
    for marker, _, missing in EDITS:
        if marker and not (work / marker).exists():
            fail(f"found no {missing}")
    if any(f != flags[0] for f in flags):
        fail("this Blood release compiles its modules with different flags")
    compile_ = [clang, *flags[0], "-Wno-unused-command-line-argument"]

    print(f"Merging {len(objects)} modules...", flush=True)
    merged = work / "merged.bc"
    run([clang, *link, *(work / f"{o}.bc" for o in objects), "-flto=full", "-Wl,--lto-emit-llvm",
         "-Xlinker", f"--lto-newpm-passes={SIMPLIFY}", "-o", merged])
    run([clang, "-S", "-emit-llvm", "-Xclang", "-disable-llvm-passes", merged, "-o", work / "merged.ll"])
    merged = work / "edited.ll"
    text, places, sizes, tables, nodes = use_one_place(let_callers_save((work / "merged.ll").read_text()))
    if sizes != (32, 32):
        fail("an expression or a node does not have 32 bytes")
    text = use_scaled_ids(use_scaled_ids(text, "expr_index", 400), "node_index", 200)
    # Clang verifies edited.ll or avx512.ll, which are made of this, as check_split_words.py needs it.
    split, _, _ = split_words(text)
    try:
        phis, functions = check_words(text, split)
    except Refused as e:
        fail(f"split_words.py did more than split words: {e}")
    if phis < 100 or functions < 200:
        fail(f"only {phis} phis and {functions} functions have a value or an error in one word")
    print(f"{functions} functions return a value and an error apart, {phis} phis split", flush=True)
    (work / "unsplit.ll").write_text(text)
    try:
        # A counted build has no AVX-512, so that it runs here. The functions that it does not have
        # then stay calls in it: the counters of the others do not depend on what is in them.
        wide = use_avx512(split, AVX512_CPU, tune) if args.avx512 else None
        text = split if args.avx512 else inline_wide(split)
    except ValueError as e:
        fail(f"cannot choose instructions for the functions on sixteen words: {e}")
    low = {f"leaner_low{i}": at for i, at in enumerate(tables[:-1])}
    segment = {"leaner_many": tables[-1], "leaner_nodes_at": nodes}
    (work / "unfixed.ll").write_text(text)

    def fixed(old):
        new, counts = fix_tables(old, low, segment)
        try:
            changed, uses = check_tables(old, new, low, segment)
        except Refused as e:
            fail(f"fixed_tables.py did more than replace addresses: {e}")
        if min(counts.values()) < 3 or counts["leaner_nodes_at"] < 100 or uses < 200:
            fail(f"found only {counts} loads of where tables are, and {uses} uses of the segment gs")
        print(f"{sum(counts.values())} loads of where tables are left out in {changed} functions, {uses} instructions use gs", flush=True)
        return new
    text, wide = fixed(text), wide and fixed(wide)
    merged.write_text(text)
    one_place, nowhere = work / "one_place.o", work / "nowhere.o"
    for file, options in [(one_place, []), (nowhere, ["-DRANGE=0"])]:
        run([clang, "-O2", "-Wall", "-Werror", "-fno-pie", *places, *options,
             "-c", ROOT / "scripts/one_place.c", "-o", file])
    (work / "places.json").write_text(json.dumps(places))

    def fast_parser(*options, check_regs=()):
        """The object of fast_parser.c, which reads with what these options allow. The functions
        check_regs have to keep their caller's registers in it."""
        # The paddings before its loops are executed: 0.15% of all instructions.
        out = work / "fast_parser.o"
        run([clang, "-O2", "-Wall", "-Werror", "-fno-pie", "-fomit-frame-pointer", "-falign-loops=1", f"-mtune={tune}", *options,
             "-c", ROOT / "scripts/fast_parser.c", "-o", out])
        if check_regs:
            code = run(["objdump", "-d", "-Mintel", "--no-show-raw-insn", out])
            for name in check_regs:
                m = re.search(rf"<(?:\w+\.)?{name}>:\n(.*?)(?=\n[0-9a-f]+ <|\Z)", code, re.DOTALL)
                if not m:
                    fail(f"fast_parser.o has no {name} function to check register preservation")
                if re.search(r"\b(?:[xyz]mm\d+|vzero\w*|call\w*)\b", m[1]):
                    fail(f"{name} in fast_parser.o uses a vector register or call and may clobber caller registers")
    fast_parser("-march=x86-64-v3", check_regs=() if wide else ("odd_node", "carry"))
    wide_options = parser_options(args.tune)
    second = work / "hc2.o"

    def link_all(blood_object, place, engines, output, *options):
        run([clang, blood_object, place, work / "fast_parser.o", *engines, *link, *options, "-o", output])
    # Only a program with a fixed address can have the address of the_hc in its instructions.
    compile_ += ["-fno-pic", "-fno-pie"]
    link += ["-no-pie"]

    def compile_and_link(name, engines, options, link_options=()):
        run([*compile_, *options, "-c", merged, "-o", work / f"{name}.o"])
        link_all(work / f"{name}.o", one_place, engines, work / name, *link_options)
        return work / name

    print("Building with counters and training...", flush=True)
    compile_hc2(clang, work, tune, False, second, ["-fprofile-generate"])
    counting = compile_and_link("counting", [second], ["-fprofile-generate"], runtime)
    # The functions that several threads use are trained as well: those that check are there twice.
    plain = work / "counting_plain"
    link_all(work / "counting.o", nowhere, [second], plain, *runtime)
    # And what checks when scripts/hc2.c does not, which it leaves nothing to in an export like Init.
    (work / "no_hc2.c").write_text("long leaner_hc2(void *words, long engine) { return words != 0 || engine; }\n")
    run([clang, "-O2", "-fno-pie", "-c", work / "no_hc2.c", "-o", work / "no_hc2.o"])
    alone, alone_plain = work / "counting_alone", work / "counting_alone_plain"
    for place, out in ((one_place, alone), (nowhere, alone_plain)):
        link_all(work / "counting.o", place, [work / "no_hc2.o"], out, *runtime)
    expected = [check(normal, e) for e in exports]
    raw = []
    for export, result in zip(exports, expected):
        if result[0]:
            fail(f"{export} is not a valid training export:\n" + "\n".join(result[1]))
        for binary in (counting, plain, alone, alone_plain):
            raw.append(work / f"{len(raw)}.profraw")
            if check(binary, export, LLVM_PROFILE_FILE=str(raw[-1])) != result:
                fail(f"the build with counters disagrees with the normal build on {export}")
    for copy, used in zip((r"\.one", ""), raw[2:]):
        counts = run([profdata, "merge", "-text", "-o", "-", used])
        if not re.search(rf"\.Hc\.eval_app\$[0-9a-f]+{copy}\n# Func Hash:\n\d+\n# Num Counters:\n\d+\n"
                         r"# Counter Values:\n(0\n)*[1-9]", counts):
            fail("the training did not use the functions that it is for")
    usual = [r for i, r in enumerate(raw) if i % 4 < 2]
    run([profdata, "merge", "-o", work / "hc2.profdata", *usual])
    # What is there for the rest must not look as often used as what always runs.
    run([profdata, "merge", "-o", work / "train.profdata",
         *(f"--weighted-input={1 if r not in usual else 20},{r}" for r in raw)])

    print("Building with the profile...", flush=True)
    if wide:
        merged = work / "avx512.ll"
        merged.write_text(wide)
        compile_ = [f"-march={AVX512_CPU}" if str(f).startswith("-march=") else f for f in compile_]
    options = [f"-fprofile-use={work / 'train.profdata'}", *TUNING]
    run([*compile_, *options, "-S", "-emit-llvm", merged, "-o", work / "optimized.ll"])
    merged = copied_and_widened(clang, lld, work, "optimized", r"leaner\.(Hc|parse|name|const)", 1000, 500)
    trained, trained_threads = work / "hc2.profdata", work / "hc2_threads.profdata"

    def train_second(what, export, raw, emulator=()):
        """Runs the program with counters `what` on `export`."""
        status, lines = check(what, export, emulator, LLVM_PROFILE_FILE=str(raw))
        if status or not any(s.startswith("OK: verified") for s in lines):
            fail(f"the build with counters fails on {export}:\n" + "\n".join(lines[-5:]))
    if wide:
        # Everything else is as in the result here, so only the second engine and fast_parser.c count.
        print("Training the second engine with AVX-512...", flush=True)
        fast_parser(*wide_options, *FAST_PARSER_COUNTS, "-fprofile-generate")
        compile_hc2(clang, work, tune, True, second, ["-fprofile-generate"])
        counting = compile_and_link("counting_second", [second], [*TUNING, "-Xclang", "-disable-llvm-passes"], runtime)
        raw = []
        for export in [*exports, *exports_second]:
            raw.append(work / f"second{len(raw)}.profraw")
            train_second(counting, export, raw[-1], args.emulator)
        trained = work / "second.profdata"
        run([profdata, "merge", "-o", trained, *raw])
        fast_parser(*wide_options, *FAST_PARSER_COUNTS, *FAST_PARSER_TUNING, f"-fprofile-use={trained}", *HC2_PROFILED[:2], check_regs=("odd_node",))
    print("Training the second engine for several threads...", flush=True)
    (work / "as_worker.c").write_text(AS_WORKER)
    run([clang, "-O2", "-fno-pie", "-c", work / "as_worker.c", "-o", work / "as_worker.o"])
    threads = work / "hc2_threads.o"
    compile_hc2(clang, work, tune, bool(wide), threads, ["-fprofile-generate"], threads=True)
    counting = compile_and_link("counting_threads", [work / "as_worker.o", threads], [*TUNING, "-Xclang", "-disable-llvm-passes"], runtime)
    raw = []
    for export in [*exports, *(exports_second if wide else ())]:
        raw.append(work / f"threads{len(raw)}.profraw")
        train_second(counting, export, raw[-1], args.emulator if wide else ())
    run([profdata, "merge", "-o", trained_threads, *raw])
    for profile, used in [(trained, "infer_app"), (trained_threads, "infer_app"), *([(trained, "read_short")] if wide else [])]:
        counts = run([profdata, "show", "--counts", f"--function={used}", profile])
        if not re.search(r"Block counts: \[[^\]]*[1-9]", counts):
            fail(f"the training did not use {used}")
    compile_hc2(clang, work, tune, bool(wide), second, [f"-fprofile-use={trained}"], lld=lld)
    compile_hc2(clang, work, tune, bool(wide), threads, [f"-fprofile-use={trained_threads}"], threads=True, lld=lld)
    optimized = compile_and_link("optimized", [second, threads], [*TUNING, "-Xclang", "-disable-llvm-passes"])
    for export, result in zip(exports, expected):
        if check(optimized, export, args.emulator) != result:
            fail(f"the optimized build disagrees with the normal build on {export}")
    shutil.copy(optimized, args.output)
    print(f"Wrote {args.output} (sha256 {digest(args.output)})")


def main():
    if sys.argv[1:2] == ["--stand-in"]:
        work, clang, tune, *args = sys.argv[2:]
        sys.exit(stand_in(Path(work), clang, tune, args))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", type=Path, default=Path("leaner"), help="default: ./leaner")
    p.add_argument("--train", type=Path, action="append", default=[], metavar="EXPORT",
                   help="valid export to train on; may be repeated (default: Lean's Init)")
    p.add_argument("--train-second", type=Path, action="append", default=[], metavar="EXPORT",
                   help="for a build with AVX-512, another export to train both forms of scripts/hc2.c on; may be repeated")
    p.add_argument("--blood", default="blood")
    p.add_argument("--clang", default=os.environ.get("BLOOD_CC", "clang"), help="default: $BLOOD_CC or clang")
    p.add_argument("--llvm-profdata", metavar="PATH", help="default: the one Clang finds")
    p.add_argument("--profile-runtime", type=Path, metavar="PATH",
                   help="libclang_rt.profile archive, if Clang does not come with it")
    p.add_argument("--tune", metavar="CPU",
                   help=f"CPU to schedule for (default: {TUNE}, and for fast_parser.c with AVX-512 sapphirerapids); the "
                        "binary still runs on any CPU that Blood targets")
    isa = p.add_mutually_exclusive_group()
    isa.add_argument("--avx2", action="store_true",
                     help="the default: the binary runs on any CPU that Blood targets")
    isa.add_argument("--avx512", action="store_true",
                     help="use AVX-512 and VAES; the binary then needs a processor that has them")
    isa.add_argument("--auto-isa", action="store_true",
                     help="--avx512 if this machine has all that it needs, and --avx2 if not: for a binary that stays here")
    p.add_argument("--emulator", type=shlex.split, default=[], metavar="COMMAND",
                   help="command to test the result with, if this processor has no AVX-512: 'sde64 -spr --'")
    p.add_argument("--work-dir", type=Path, help="keep intermediate files in this new directory")
    args = p.parse_args()
    if (sys.platform, platform.machine()) != ("linux", "x86_64"):
        fail("only Linux x86-64 is supported")
    args.avx512 = use_wide(args, processor_flags())
    if args.work_dir:
        args.work_dir.mkdir(parents=True)
        build(args, args.work_dir.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="leaner-optimized-") as directory:
            build(args, Path(directory))


if __name__ == "__main__":
    main()
