"""Keep ids in 64 bits where they go round a loop, in LLVM IR that is already optimised.

An id has 32 bits in memory, and an address needs it with 64. Whatever writes a 32-bit register
clears the rest of it, so the `zext` next to a load costs nothing. But of a phi LLVM does not know
that each way to it has done so, and computes `zext i32 %phi to i64` with an instruction of its
own, which needs a register for each of the two at times. This makes such a phi one of i64, with
the `zext` right behind each instruction that computes one of its values.

A wrong choice costs time and nothing else: check_widened_ids.py, which build_optimized.py runs
on the result, accepts nothing but values that are the same ones with 64 bits.
"""
import re

NAME = r"%[\w.$-]+"
LABEL = rf'(?:{NAME}|%"[^"]*")'
VALUE = re.compile(rf"  ({NAME}) = (.*)")
PHI = re.compile(rf"phi i32 (\[ (?:{NAME}|-?\d+), {LABEL} \](?:, \[ (?:{NAME}|-?\d+), {LABEL} \])*)")
ZEXT = re.compile(rf"zext (?:nneg )?i32 ({NAME}) to i64")
# What leaves its result in a register whose upper half is clear, or in one that is copied anyway.
CLEARS = {"load", "add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "udiv", "urem", "trunc",
          "select", "freeze", "extractvalue", "call", "tail"}


def widen_function(lines):
    """The lines with wider phis, and the numbers of phis and of extensions that are gone."""
    values, phis, extended = {}, {}, {}
    for i, line in enumerate(lines):
        if m := VALUE.fullmatch(line):
            values[m[1]] = i, m[2]
            if p := PHI.fullmatch(m[2]):
                phis[m[1]] = re.findall(rf"\[ ({NAME}|-?\d+), ({LABEL}) \]", p[1])
            elif z := ZEXT.fullmatch(m[2]):
                extended.setdefault(z[1], []).append(m[1])

    # Undefined values, and what is computed from them, are left alone.
    unclear, before = set(), None
    if any("undef" in text or "poison" in text for _, text in values.values()):
        uses = {v: set(re.findall(NAME, text)) for v, (_, text) in values.items()}
        while before != len(unclear):
            before = len(unclear)
            unclear |= {v for v, (_, text) in values.items() if v not in unclear and (
                re.search(r"\b(?:undef|poison)\b", text) or uses[v] & unclear and
                not re.match(r"(?:load|freeze|(?:tail )?call) ", text))}

    def together(v):
        """The phis that have to be wide if this one is, or None if one of them cannot be."""
        found, todo = set(), [v]
        while todo:
            v = todo.pop()
            if v in found:
                continue
            found.add(v)
            for a, _ in phis[v]:
                if a in phis:
                    todo.append(a)
                elif a in unclear or a[0] == "%" and (a not in values or values[a][1].split()[0] not in CLEARS):
                    return None
        return None if found & unclear else found
    wide = set()
    for v in extended:
        if v in phis and v not in wide:
            wide |= together(v) or set()
    if not wide:
        return lines, 0, 0

    names = {v: "%n32." + v[1:] for v in wide}
    for v in wide:
        names.update((z, "%w64." + v[1:]) for z in extended.get(v, ()))
    gone = {values[z][0] for v in wide for z in extended.get(v, ())}
    behind, done = {}, set()
    for v in sorted(wide, key=lambda v: values[v][0]):
        i, parts = values[v][0], []
        for a, label in phis[v]:
            if a[0] != "%":
                parts.append(f"[ {int(a) % 2**32}, {label} ]")
                continue
            parts.append(f"[ %w64.{a[1:]}, {label} ]")
            if a not in wide and a not in done:
                done.add(a)
                behind.setdefault(values[a][0], []).append(f"  %w64.{a[1:]} = zext i32 {a} to i64")
        lines[i] = f"  %w64.{v[1:]} = phi i64 " + ", ".join(parts)
        # Nothing may come between the phis of a block.
        while re.match(rf"  {NAME} = phi ", lines[i + 1]):
            i += 1
        behind.setdefault(i, []).append(f"  {names[v]} = trunc i64 %w64.{v[1:]} to i32")
    out = []
    for i, line in enumerate(lines):
        if i not in gone:
            # Text in quotes is no use of a value.
            out.append(re.sub(rf'"[^"]*"|{NAME}', lambda m: names.get(m[0], m[0]), line))
        out += behind.get(i, ())
    return out, len(wide), len(gone)


def widen_ids(text):
    """The text of the module with wider phis, and the numbers of phis and of extensions that are gone."""
    phis = gone = 0

    def one(m):
        nonlocal phis, gone
        lines, p, g = widen_function(m[0].split("\n"))
        phis, gone = phis + p, gone + g
        return "\n".join(lines)
    text = re.sub(r"^define [^\n]*\n.*?^\}$", one, text, flags=re.DOTALL | re.MULTILINE)
    return text, phis, gone
