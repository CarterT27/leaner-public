#!/usr/bin/env python3
"""Check that widen_ids.py changed nothing but how many bits some values have.

    python3 scripts/check_widened_ids.py BEFORE.ll AFTER.ll

LLVM's own verifier must pass AFTER: it finds a value of another type than its use says, a value
that is used where it may not have been computed, and a phi that does not fit the blocks before it.
In build_optimized.py it does not see BEFORE, which late_copies.py made. This finds everything else, without trusting widen_ids.py, with which it shares
no code. The only things that AFTER may have done in a function are, for some phis %X of i32,

  * `%w64.X = phi i64 ...` in place of `%X = phi i32 ...`, with the same blocks in the same order,
    and for each constant the same one from 0 to 2^32 - 1, for each value %A the value %w64.A;
  * `%w64.A = zext i32 %A to i64` for a value %A that is none of these phis;
  * `%n32.X = trunc i64 %w64.X to i32`, and %n32.X wherever BEFORE uses %X;
  * no `%Z = zext i32 %X to i64` any more, and %w64.X wherever BEFORE uses %Z.

What remains must be BEFORE to the letter, line by line.

Why this is enough: %w64.V is always %V with 32 zeros in front of it. For a `zext` that is what it
says. A phi takes one of its values, by the block that control comes from, and as each of these is
the value or constant of BEFORE with zeros in front, so is the phi; the first time round there are
only values from outside. So the low half is %X, and the whole is what %Z was. What LLVM leaves
undefined (undef, poison) could be read differently each time, so none of these values may be
computed from that. `zext nneg` promises that %X is not negative; not to use the promise is right.

As in check_late_copies.py, it is assumed that what a load reads was written before, and that what
a call returns or a function gets for a parameter is defined, with `noundef` or without.

Anything unexpected is an error. This may refuse a right change, but not pass a wrong one.
"""
import re

from _ir_check_common import Refused, compare_files, need  # noqa: F401  (Refused is for callers)

WORD = re.compile(r'"[^"]*"|%(?:[A-Za-z0-9$_.-]+|"[^"]*")')
DEFINES = re.compile(r'  (%(?:[A-Za-z0-9$_.-]+|"[^"]*")) = (.*)')
PHI_START = "phi i32 "
PART = re.compile(r'\[ (%[A-Za-z0-9$_.-]+|-?[0-9]+), (%[A-Za-z0-9$_.-]+|%"[^"]*") \]')
SETTLES = ("load ", "freeze ", "call ", "tail call ", "notail call ", "invoke ", "alloca ")
WIDE, NARROW = "%w64.", "%n32."


def names_in(text):
    return [w for w in WORD.findall(text) if w[0] == "%"]


def with_names(text, new):
    return WORD.sub(lambda m: new.get(m[0], m[0]), text)


def undefined(values):
    """The values that are undefined, or computed from such without a load, a call or a freeze between."""
    users, reached = {}, []
    for name, text in values.items():
        for operand in names_in(text):
            users.setdefault(operand, set()).add(name)
        if re.search(r"\b(?:undef|poison)\b", text):
            reached.append(name)
    found = set(reached)
    while reached:
        for user in users.get(reached.pop(), ()):
            if user not in found and not values[user].startswith(SETTLES):
                found.add(user)
                reached.append(user)
    return found


def check_function(old, new):
    """The number of phis that are wider and of extensions that are gone."""
    before = {}
    for line in old:
        if m := DEFINES.fullmatch(line):
            need(m[1] not in before, "a value that is computed twice", line)
            before[m[1]] = m[2]
    unclear = undefined(before)

    # What AFTER says about the new names. Every line with one on its left side is judged here.
    phis, zexts, truncs = {}, set(), set()
    for line in new:
        m = DEFINES.fullmatch(line)
        if not m or not m[1].startswith((WIDE, NARROW)):
            continue
        base = "%" + m[1][len(WIDE):]
        need(base in before, "a new name for no value", line)
        need(base not in unclear, "a value that may be undefined", line)
        if m[1].startswith(NARROW):
            need(m[2] == f"trunc i64 {WIDE}{base[1:]} to i32" and base not in truncs, "a low half that is not one", line)
            truncs.add(base)
        elif m[2].startswith("phi "):
            need(base not in phis, "a phi that is there twice", line)
            phis[base] = m[2]
        else:
            need(m[2] == f"zext i32 {base} to i64" and base not in zexts, "a wider value that is not one", line)
            zexts.add(base)
    need(phis.keys() == truncs and not phis.keys() & zexts, "phis without a low half, or low halves without a phi", new[0])

    # Each wider phi, made anew from the one in BEFORE.
    for name, text in phis.items():
        was = before[name]
        need(was.startswith(PHI_START), "a wider phi of something else", name, was)
        parts = PART.findall(was[len(PHI_START):])
        need(", ".join(f"[ {a}, {b} ]" for a, b in parts) == was[len(PHI_START):], "a phi that cannot be read", was)
        wider = []
        for value, block in parts:
            if value.startswith("%"):
                need(value in phis or value in zexts, "a part of a phi that is not wider", value, was)
                wider.append(f"[ {WIDE}{value[1:]}, {block} ]")
            else:
                n = int(value)
                need(-2**31 <= n < 2**32, "a constant of more than 32 bits", was)
                wider.append(f"[ {n + 2**32 if n < 0 else n}, {block} ]")
        need(text == "phi i64 " + ", ".join(wider), "a phi with other parts", was, text)

    # The rest, line by line.
    gone = {}
    for name, text in before.items():
        m = re.fullmatch(r"zext (?:nneg )?i32 (%[A-Za-z0-9$_.-]+) to i64", text)
        if m and m[1] in phis and name[1] != '"':
            gone[name] = WIDE + m[1][1:]
    left = []
    for line in old:
        m = DEFINES.fullmatch(line)
        if m and m[1] in gone:
            continue
        left.append("phi " + m[1] if m and m[1] in phis else with_names(line, gone))
    low = {NARROW + name[1:]: name for name in phis}
    right = []
    for line in new:
        m = DEFINES.fullmatch(line)
        if m and m[1].startswith((WIDE, NARROW)):
            if m[2].startswith("phi "):
                right.append("phi %" + m[1][len(WIDE):])
            continue
        for name in names_in(line):
            need(name not in phis and name not in gone, "a use of a value that is gone", line)
            need(not name.startswith(NARROW) or name in low, "a low half that is not made", line)
        right.append(with_names(line, low))
    for a, b in zip(left, right):
        need(a == b, "a line that is different", a, b)
    need(len(left) == len(right), "lines that are missing or new", new[0])
    return len(phis), len(gone)


def functions(text):
    """The text before, between and behind the functions, and the lines of each function."""
    outside, inside, body = [[]], [], None
    for line in text.split("\n"):
        if line.startswith("define "):
            need(body is None, "a function within a function", line)
            body = []
        (outside[-1] if body is None else body).append(line)
        if body is not None and line == "}":
            inside.append(body)
            outside.append([])
            body = None
    need(body is None, "a function without an end")
    return outside, inside


def check(before, after):
    """Raises Refused, or returns how many functions changed, wider phis and extensions that are gone."""
    need(WIDE not in before and NARROW not in before, "the module already has names like the new ones")
    (around, old), (still, new) = functions(before), functions(after)
    need(around == still, "a change outside of functions")
    changed = phis = gone = 0
    for a, b in zip(old, new):
        if a != b:
            need(a[0] == b[0], "another function", a[0], b[0])
            p, g = check_function(a, b)
            changed, phis, gone = changed + 1, phis + p, gone + g
    return changed, phis, gone


def main():
    compare_files(check, "{} functions changed: {} phis with 64 bits, {} extensions gone, all as before")


if __name__ == "__main__":
    main()
