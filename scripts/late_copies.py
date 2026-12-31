"""Compute cheap values again where they are used, in LLVM IR that is already optimised.

LLVM computes each value once and keeps it in a register or on the stack until its last use.
In functions as large as the evaluator's nearly every such value ends up on the stack, and is
stored and loaded for what one instruction could compute again, or an address could contain.
This copies an instruction like `zext i32 %x to i64` into each block that uses its value, if
these blocks together run less often than the one that computes it.

An address in a table of scripts/one_place.c is a constant and an index. The instruction that uses
it can add these itself, for nothing, so each block that uses one gets its own copy, however often
it runs. For that, an entry's size is first multiplied apart from the address if it is too large for
an instruction to do that as well.

A wrong choice costs time and nothing else: check_late_copies.py, which build_optimized.py
runs on the result, accepts nothing but copies of values.
"""
import collections
import re

NAME = re.compile(r"%[\w.$-]+")
LABEL = re.compile(r'("[^"]+"|[\w.$-]+):')
GEP = r"getelementptr (?:inbounds |nuw |nusw )*"
CHEAP = re.compile("|".join([
    r"zext (?:nneg )?i32 %\S+ to i64",
    GEP + r"\[\d+ x i8\], ptr [^\s\"]+, i64 %\S+",
    r"(?:shl|add|and|or|xor|lshr) (?:nuw |nsw |exact |disjoint )*i(?:8|16|32|64) %\S+, -?\d+",
    r"trunc (?:nuw |nsw )*i64 %\S+ to i32",
]))
PLACE = re.compile(GEP + r"(?:\[(\d+) x i8\]|i8), (ptr (?:addrspace\(256\) )?@leaner_\w+), i64 (%\S+)")
FIELD = re.compile(GEP + r"i8, ptr (?:addrspace\(256\) )?(%[\w.$-]+), i64 -?\d+")


def places_apart(lines):
    """With `shl` for the size of an entry where an instruction cannot have it as a factor."""
    out = []
    for line in lines:
        m = re.match(r"  %([\w.$-]+) = (.*?)(?:, !\w+ !\d+)*$", line)
        place = m and PLACE.fullmatch(m[2])
        size = int(place[1] or 1) if place else 0
        if size > 8 and size & size - 1 == 0:
            out += [f"  %at.{m[1]} = shl i64 {place[3]}, {size.bit_length() - 1}",
                    f"  %{m[1]} = getelementptr i8, {place[2]}, i64 %at.{m[1]}"]
        else:
            out.append(line)
    return out


def frequencies(report):
    """Function -> how often each of its blocks runs per call, from LLVM's print<block-freq>."""
    out, blocks = {}, []
    for line in report.splitlines():
        if line.startswith("block-frequency-info: "):
            blocks = out[line.split(": ", 1)[1]] = []
        elif m := re.match(r" - .*?: float = ([\d.eE+-]+),", line):
            blocks.append(float(m[1]))
    return out


def copy_values(text, report, wanted):
    """`text` with copies, in the functions whose name the pattern `wanted` finds, and their number."""
    often, count, skipped = frequencies(report), 0, []

    def one(found):
        nonlocal count
        lines = found[0].split("\n")
        name = re.search(r'@(?:"([^"]+)"|([\w.$-]+))\(', lines[0])
        name = name[1] or name[2]
        if not re.search(wanted, name):
            return found[0]
        lines = places_apart(lines)
        # The first block may have no label. LLVM's report has the blocks in the same order.
        block, labels = [0] * len(lines), 0
        for i, line in enumerate(lines[1:], 1):
            if LABEL.match(line) or i == 1:
                labels += 1
            block[i] = labels - 1
        runs = often.get(name, [])
        if len(runs) != labels:
            skipped.append(name)
            return found[0]

        values, uses, free = {}, collections.defaultdict(list), set()
        for i, line in enumerate(lines):
            m = re.match(r"  (%[\w.$-]+) = (.*?)(?:, !\w+ !\d+)*$", line)
            if m and (CHEAP.fullmatch(m[2]) or PLACE.fullmatch(m[2]) or FIELD.fullmatch(m[2])):
                values[m[1]] = i, m[2]
                if PLACE.fullmatch(m[2]):
                    free.add(m[1])
        # So is a field of what is at such an address.
        while more := {v for v, (_, what) in values.items()
                       if v not in free and (f := FIELD.fullmatch(what)) and f[1] in free}:
            free |= more
        # What is computed from something undefined may differ from one use to the next.
        undefined, grown = set(), True
        while grown:
            grown = False
            for line in lines:
                m = re.match(r"  (%[\w.$-]+) = (?!freeze |load |(?:tail )?call |invoke )(.*)", line)
                if m and m[1] not in undefined and (
                        re.search(r"\b(?:undef|poison)\b", m[2]) or undefined.intersection(NAME.findall(m[2]))):
                    undefined.add(m[1])
                    grown = True
        for i, line in enumerate(lines[1:], 1):
            for v in set(NAME.findall(line.split(" = ", 1)[-1] if line.startswith("  %") else line)):
                if v in values:
                    uses[v].append(i)
        before, renamed = collections.defaultdict(list), collections.defaultdict(dict)
        for v, (at, what) in values.items():
            # A phi needs the value in a register. For what is free, the other uses do not mind.
            here = [i for i in uses[v] if v not in free or " = phi " not in lines[i]]
            far = collections.defaultdict(list)
            for i in here:
                if block[i] != block[at]:
                    far[block[i]].append(i)
            if (not far or v not in free and sum(runs[b] for b in far) >= runs[block[at]]
                    or v in undefined
                    # Not in a phi, nor in the later lines of a switch or an invoke.
                    or any(" = phi " in lines[i] or not re.match(r"  \S", lines[i]) for i in here)):
                continue
            for places in far.values():
                # With a copy of the address that a field belongs to, and so on.
                need = [v]
                while (f := FIELD.fullmatch(values[need[-1]][1])) and f[1] in free and f[1] not in undefined:
                    need.append(f[1])
                source = None
                for w in reversed(need):
                    count += 1
                    copy, text = f"%late.{w[1:]}.{count}", values[w][1]
                    if source:
                        text = text.replace(f"{source[0]},", f"{source[1]},")
                    before[places[0]].append(f"  {copy} = {text}")
                    source = w, copy
                for i in places:
                    renamed[i][v] = copy
        out = []
        for i, line in enumerate(lines):
            out += before[i]
            out.append(NAME.sub(lambda m, new=renamed[i]: new.get(m[0], m[0]), line) if i in renamed else line)
        # What nothing uses any more goes, and with it perhaps the last use of another one.
        while True:
            used = collections.Counter(v for line in out for v in NAME.findall(line))
            rest = [line for line in out
                    if not ((m := re.match(r"  (%[\w.$-]+) = ", line)) and used[m[1]] == 1
                            and (m[1] in values or m[1].startswith("%late.")))]
            if len(rest) == len(out):
                return "\n".join(out)
            out = rest

    text = re.sub(r"^define .*?^\}$", one, text, flags=re.DOTALL | re.MULTILINE)
    return text, count, skipped
