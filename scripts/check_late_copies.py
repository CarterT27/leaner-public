#!/usr/bin/env python3
"""Check that late_copies.py changed nothing but where some values are computed.

    python3 scripts/check_late_copies.py BEFORE.ll AFTER.ll

LLVM's own verifier must pass BEFORE, and AFTER or what is made of it: it finds a value that is
used where it may not have been computed. In build_optimized.py Clang reads what widen_ids.py makes
of AFTER, which has each of these uses, or one of the same value with 64 bits. This finds everything
else, without trusting late_copies.py, with which it shares no code. The only things that AFTER may
have done are to

  * add an instruction `%late.V.N = ...`, a copy of the instruction in the same function that
    computes %V in BEFORE;
  * use %late.V.N where BEFORE uses %V, but not in a phi;
  * leave out an instruction that computes a value nothing uses any more.

Before that it may have written an address in a table of scripts/one_place.c in two steps. This
script does the same to BEFORE by itself, see two_steps, and compares with the result.

Both the copied and the omitted instructions must be of the few kinds in SIMPLE: conversions,
arithmetic and addresses, with a constant for one operand or none. They read no memory, have
no effect and cannot trap. Whatever a copy is called, it is compared: when each %late.V.N is
written as %V again, the copy must read like the instruction for %V, flags included, and what
remains must be BEFORE to the letter, apart from the omitted lines.

Why this is enough: a value of SSA form that may be used at some place still has, there, the
operands from which it was computed. For if an operand could have been computed anew since,
there would be a way from there to that place around the instruction, and LLVM's verifier
would have refused the use. So the same operation on the same operands gives the same value
wherever both may be used. What LLVM leaves undefined (undef, poison) could be read differently
each time, so no copy may be of a value that is computed from that.

This is assumed and not checked: what a load reads was written before, what a call returns is
defined, and so is what a function gets for a parameter, whether that says `noundef` or not. LLVM
takes the content of an `alloca` that nothing was stored to for undef, and of the copies about one
in ten is computed from what a load reads from an `alloca`. Blood has no variables without a value,
so there should be no such load. If there were one, BEFORE would already compute with an arbitrary
value.

Anything unexpected is an error. This may refuse a right change, but not pass a wrong one.
"""
import re

from _ir_check_common import Refused, compare_files, refuse  # noqa: F401  (Refused is for callers)

COPY = re.compile(r"%late\.([A-Za-z0-9$_.-]+?)\.([0-9]+)(?![A-Za-z0-9$_.-])")
NAME = re.compile(r'%(?:[A-Za-z0-9$_.-]+|"[^"]*")|"[^"]*"')
VALUE = re.compile(r'  (%(?:[A-Za-z0-9$_.-]+|"[^"]*")) = (.*)')
ATTACHED = re.compile(r"(?:, ![A-Za-z0-9_.]+ ![0-9]+)+$")
SETTLED = re.compile(r"(?:freeze|load|(?:(?:tail|musttail|notail) )?call|invoke|alloca|cmpxchg|atomicrmw|landingpad) ")
QUOTED = re.compile(r'"[^"]*"')
V, INT, NUM, SYM = r"%[A-Za-z0-9$_.-]+", r"i(?:8|16|32|64|128)", r"-?[0-9]+", r'@(?:[A-Za-z0-9$_.-]+|"[^"\\]+")'
SIMPLE = re.compile("|".join([
    rf"zext (?:nneg )?i(?:1|8|16|32|64) {V} to {INT}",
    rf"trunc (?:nuw |nsw )*{INT} {V} to i(?:1|8|16|32|64)",
    rf"(?:add|sub|shl) (?:nuw |nsw )*{INT} {V}, {NUM}",
    rf"lshr (?:exact )?{INT} {V}, {NUM}",
    rf"or (?:disjoint )?{INT} {V}, {NUM}",
    rf"(?:and|xor) {INT} {V}, {NUM}",
    rf"getelementptr (?:inbounds |nuw |nusw )*(?:i8|\[[0-9]+ x i8\]), ptr (?:addrspace\(256\) )?(?:{V}|{SYM}), i64 (?:{V}|{NUM})",
]))


def names_in(text):
    """The names of values in the text. What else is in quotes is no use of a value."""
    return [name for name in NAME.findall(text) if name[0] == "%"]


def pieces(text):
    """The module as [(is it a function, its lines)]."""
    out, lines, inside = [], [], False
    for line in text.split("\n"):
        if line.startswith("define "):
            if inside:
                refuse("a function within a function", line)
            out.append((False, lines))
            lines, inside = [], True
        lines.append(line)
        if inside and line == "}":
            out.append((True, lines))
            lines, inside = [], False
    if inside:
        refuse("a function without an end", lines[0])
    out.append((False, lines))
    return out


def original(line):
    """`line` with the copies called what they are copies of."""
    if "%late" not in line:
        return line
    # Text in quotes is no use of a value.
    bare = QUOTED.sub('""', line)
    if len(COPY.findall(bare)) != line.count("%late"):
        refuse("a name that is no copy's", line)
    if (m := VALUE.fullmatch(line)) and m[2].startswith("phi "):
        refuse("a phi uses a copy", line)
    return COPY.sub(r"%\1", line)


def two_steps(old):
    """`old` with each `%V = getelementptr [2^K x i8], @leaner_T, i64 %I`, for K above 3, written as
    `%at.V = shl i64 %I, K` and `%V = getelementptr i8, @leaner_T, i64 %at.V`. Both are the address of
    the table plus 2^K * %I, modulo 2^64. No flag is left that would make either of them poison."""
    out = []
    for line in old:
        if "at." in line and any(name.startswith(("%at.", '%"at.')) for name in names_in(line)):
            refuse("the module already has names like those of indices", line)
        m = VALUE.fullmatch(line)
        a = m and re.fullmatch(r"getelementptr (?:inbounds |nuw |nusw )*\[([0-9]+) x i8\], "
                               rf"(ptr|ptr addrspace\(256\)) (@leaner_[a-z0-9_]+), i64 ({V})", ATTACHED.sub("", m[2]))
        k = next((k for k in range(4, 32) if a and int(a[1]) == 2 ** k), None)
        if k and m[1][1] != '"':
            index = "%at." + m[1][1:]
            out.append(f"  {index} = shl i64 {a[4]}, {k}")
            line = f"  {m[1]} = getelementptr i8, {a[2]} {a[3]}, i64 {index}"
        out.append(line)
    return out


def check_function(old, new):
    """The number of copies and of omitted instructions."""
    old = two_steps(old)
    values = {}
    for line in old:
        if m := VALUE.fullmatch(line):
            if m[1] in values:
                refuse("a value that is computed twice", line)
            values[m[1]] = ATTACHED.sub("", m[2])

    # Values that may be undefined, or are computed from such: all but what memory or a call
    # returns, and what freeze settles.
    readers = {}
    for name, text in values.items():
        for operand in set(names_in(text)):
            readers.setdefault(operand, []).append(name)
    doubtful = {n for n, text in values.items() if re.search(r"\b(?:undef|poison)\b", text)}
    todo = list(doubtful)
    while todo:
        for name in readers.get(todo.pop(), ()):
            if name not in doubtful and not SETTLED.match(values[name]):
                doubtful.add(name)
                todo.append(name)

    def simple(name):
        text = values.get(name)
        if text is None or not SIMPLE.fullmatch(text):
            refuse(f"{name} is not known to be a simple value", str(text))
        return text

    made, omitted, at = set(), set(), 0
    for line in new:
        m = VALUE.fullmatch(line)
        if m and (c := COPY.fullmatch(m[1])):
            text = simple("%" + c[1])
            if m[1] in made:
                refuse("a copy that is made twice", line)
            made.add(m[1])
            if original("  " + m[2])[2:] != text:
                refuse("a copy that differs from its original", line, text)
            if "%" + c[1] in doubtful:
                refuse("a copy of a value that may be undefined", line)
            continue
        if m and m[1].startswith("%late"):
            refuse("a name that is no copy's", line)
        line = original(line)
        while at < len(old) and old[at] != line:
            left_out = VALUE.fullmatch(old[at])
            if not left_out:
                refuse("a line that is missing or different", old[at], line)
            simple(left_out[1])
            omitted.add(left_out[1])
            at += 1
        if at == len(old):
            refuse("a line that is new or in another place", line)
        at += 1
    if at != len(old):
        refuse("lines are missing at the end", old[at])
    for line in new:
        for name in names_in(line):
            if name in omitted or name.startswith("%late") and name not in made:
                refuse(f"{name} is used but not computed", line)
    return len(made), len(omitted)


def check(before, after):
    """Raises Refused, or returns how many functions changed, copies and omitted instructions."""
    if "%late" in before or '%"late' in before:
        refuse("the module already has names like those of copies")
    old, new = pieces(before), pieces(after)
    if len(old) != len(new):
        refuse("another number of functions")
    changed = copies = omitted = 0
    for (is_function, a), (still, b) in zip(old, new):
        if a == b:
            continue
        if not is_function or not still:
            refuse("a change outside of functions", *next(((x, y) for x, y in zip(a, b) if x != y), ("", "")))
        if a[0] != b[0]:
            refuse("another function", a[0], b[0])
        c, o = check_function(a, b)
        changed, copies, omitted = changed + 1, copies + c, omitted + o
    return changed, copies, omitted


def main():
    compare_files(check, "{} functions changed: {} copies, {} instructions left out, all as before")


if __name__ == "__main__":
    main()
