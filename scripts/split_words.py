"""Keep a value and its error apart, in LLVM IR that is not optimised yet.

What fails and gives 32 bits has the type { i64 } in Blood's IR. The error is the low half of the
word, the value the high half. LLVM keeps that word whole: it shifts the value up, tests the error,
and shifts the value down again, even for what comes from a cache and cannot have failed. Both steps
here split a word x into x >> 32 and its low 32 bits, and make x again where it is used. That is
right for any x, and LLVM removes what cancels.

  1. A phi of such words becomes two phis, one of each half.
  2. A function that returns one gives back the halves in two registers.

check_split_words.py, which build_optimized.py runs on the result, accepts nothing else.
"""
import re

WHOLE, HALVES = "{ i64 }", "{ i32, i32 }"
V = r"%[\w.]+"
WORD = re.compile(rf"  \S+ = (?:shl nuw i64 {V}, 32|extractvalue \{{ i64(?:, i64){{0,2}} \}} {V}, 0"
                  rf"|or disjoint i64 {V}, 1|and i64 {V}, -4294967296)")
HEAD = re.compile(r'define internal (?:\w+ )?\{ i64 \} (@"[^"]+")\(')
CALL = re.compile(rf'(  ({V}) = (?:tail |notail )?call (?:\w+ )?)\{{ i64 \}} (@"[^"]+")(\(.*)')
RETURN = re.compile(rf"  ret \{{ i64 \}} ({V}|zeroinitializer|\{{ i64 -?\d+ \}})")


def values(lines):
    return {line.split(" = ", 1)[0].strip(): line for line in lines if line.startswith("  %") and " = " in line}


def phi_parts(line):
    """[(value, block)] of a phi of 64 bits; None if any part of it is not understood."""
    parts = re.findall(rf"\[ ({V}|-?\d+), ({V}) \]", line)
    whole = " = phi i64 " + ", ".join(f"[ {x}, {b} ]" for x, b in parts)
    return parts if parts and line == line.split(" = ", 1)[0] + whole else None


def split_phis(lines):
    """The lines of a function with the phis of words split, and the number of those."""
    made = values(lines)
    phis = {v: p for v, line in made.items() if " = phi i64 " in line and (p := phi_parts(line))}
    words = set(phis)
    while bad := {v for v in words if not all(
            x in words or not x.startswith("%") or WORD.fullmatch(made.get(x, "")) for x, _ in phis[v])}:
        words -= bad
    # Only where some part is a value or an error; another number may be masked in the same way.
    words = [v for v in phis if v in words and any(
        re.search(r"shl nuw|extractvalue", made.get(x, "")) for x, _ in phis[v])]
    if not words:
        return lines, 0
    blocks, label = {None: []}, None
    for line in lines[1:-1]:
        if m := re.match(r"([\w.]+):", line):
            label = "%" + m[1]
            blocks[label] = []
        blocks[label].append(line)

    def new(x):
        return "%split.j" + x[1:] if x in words else x

    before, joins = {b: [] for b in blocks}, {b: ([], []) for b in blocks}
    for v in words:
        n, halves = v[1:], {}
        for x, b in phis[v]:
            if b in halves:
                continue
            halves[b] = k = f"{n}.{len(halves)}"
            # The first block has no label.
            before[b if b in blocks else None] += [
                f"  %split.s{k} = lshr i64 {new(x)}, 32",
                f"  %split.h{k} = trunc i64 %split.s{k} to i32",
                f"  %split.l{k} = trunc i64 {new(x)} to i32"]
        heads, tails = joins[next(b for b, ls in blocks.items() if made[v] in ls)]
        heads += [f"  %split.{h}{n} = phi i32 " + ", ".join(f"[ %split.{h}{halves[b]}, {b} ]" for _, b in phis[v])
                  for h in "hl"]
        tails += [f"  %split.x{n} = zext i32 %split.h{n} to i64",
                  f"  %split.y{n} = zext i32 %split.l{n} to i64",
                  f"  %split.z{n} = shl nuw i64 %split.x{n}, 32",
                  f"  %split.j{n} = or disjoint i64 %split.z{n}, %split.y{n}"]
    out = [lines[0]]
    for b, ls in blocks.items():
        if not ls:  # the first block has a label after all
            continue
        # The old phi stays and has no use, so that the numbers of the values stay as they are.
        old = [line if line.split(" = ", 1)[0].strip() in words else re.sub(V, lambda m: new(m[0]), line) for line in ls]
        at = next(i for i, line in enumerate(ls) if line.startswith("  ") and " = phi " not in line)
        end = max(i for i, line in enumerate(ls) if re.match(r"  (?:br|switch|ret|unreachable)\b", line))
        out += old[:at] + joins[b][0] + joins[b][1] + old[at:end] + before[b] + old[end:]
    return [*out, lines[-1]], len(words)


def splittable(lines):
    """The functions whose results can be split: each mention is the definition or an ordinary call."""
    names, name = set(), None
    for line in lines:
        if line.startswith("define "):
            m = HEAD.match(line)
            name = m and m[1]
            if name:
                names.add(name)
        elif name and line.startswith("  ret ") and not RETURN.fullmatch(line):
            names.discard(name)
    for line in lines:
        if m := HEAD.match(line):
            line = line.replace(m[1], "", 1)
        elif m := CALL.fullmatch(line):
            line = line.replace(m[3], "", 1)
        for other in re.findall(r'@"[^"]+"', line):
            names.discard(other)
    return names


def split_results(lines):
    names, out, name, k = splittable(lines), [], None, 0
    for line in lines:
        k += 1
        if line.startswith("define "):
            m = HEAD.match(line)
            name = m and m[1] in names
            out.append(line.replace(WHOLE, HALVES, 1) if name else line)
        elif name and line.startswith("  ret "):
            out += [f"  %split.w{k} = extractvalue {WHOLE} {line[len('  ret ' + WHOLE) + 1:]}, 0",
                    f"  %split.s{k} = lshr i64 %split.w{k}, 32",
                    f"  %split.v{k} = trunc i64 %split.s{k} to i32",
                    f"  %split.e{k} = trunc i64 %split.w{k} to i32",
                    f"  %split.p{k} = insertvalue {HALVES} poison, i32 %split.v{k}, 0",
                    f"  %split.r{k} = insertvalue {HALVES} %split.p{k}, i32 %split.e{k}, 1",
                    f"  ret {HALVES} %split.r{k}"]
        elif (m := CALL.fullmatch(line)) and m[3] in names:
            out += [f"{m[1].replace(m[2], f'%split.c{k}', 1)}{HALVES} {m[3]}{m[4]}",
                    f"  %split.v{k} = extractvalue {HALVES} %split.c{k}, 0",
                    f"  %split.e{k} = extractvalue {HALVES} %split.c{k}, 1",
                    f"  %split.x{k} = zext i32 %split.v{k} to i64",
                    f"  %split.y{k} = zext i32 %split.e{k} to i64",
                    f"  %split.s{k} = shl nuw i64 %split.x{k}, 32",
                    f"  %split.w{k} = or disjoint i64 %split.s{k}, %split.y{k}",
                    f"  {m[2]} = insertvalue {WHOLE} poison, i64 %split.w{k}, 0"]
        else:
            out.append(line)
    return out, len(names)


def split_words(text):
    """`text` with both steps, the number of phis and the number of functions."""
    out, body, phis = [], None, 0
    for line in text.split("\n"):
        if line.startswith("define "):
            body = []
        if body is None:
            out.append(line)
            continue
        body.append(line)
        if line == "}":
            lines, n = split_phis(body)
            out += lines
            phis, body = phis + n, None
    out, functions = split_results(out)
    return "\n".join(out), phis, functions
