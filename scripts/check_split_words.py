#!/usr/bin/env python3
"""Check that split_words.py changed nothing but how 64-bit words are passed on.

    python3 scripts/check_split_words.py BEFORE.ll AFTER.ll

LLVM's own verifier must pass AFTER, or what is made of it: it finds a value that is used where it
may not have been computed, and a phi that does not fit the blocks before it. In build_optimized.py
Clang reads neither file, but what the next steps make of AFTER, which has all of these uses and phis.
The verifier does not compare the type of a call with that of the function, so this does. Nothing here
trusts split_words.py, with which it shares no code.

Let hi(x) be `trunc (x >> 32)`, lo(x) `trunc x`, and join(h, l) `zext h << 32 | zext l`. For
every x of 64 bits, join(hi(x), lo(x)) is x. All values that AFTER adds are called %split.*, and
they are only of the kinds in ADDED, which have no effect and cannot trap. What they are called
says nothing: they are written out down to the values of BEFORE, and must then read as follows.

  * %split.jN is join(H, L), where BEFORE has `%N = phi i64 [ a, A ], [ b, B ] ..`, H is the phi
    of hi(a) from A, hi(b) from B .., and L that of lo(a), lo(b) .. in the same order. The halves
    are computed in A, B .. themselves, and H and L in the block of %N. So %split.jN is %N, each
    time that the block is entered, and AFTER may use it in place of %N.
  * A function F of BEFORE that returns { i64 } may return { i32, i32 }: { hi(x), lo(x) } for
    the word x that BEFORE returns there, which is a value, 0 or a number. Then each call of F in
    AFTER is followed by { join(first, second) }, which takes the place and the name of the call
    in BEFORE.

For the second, F must be internal, and any mention of F besides its definition be the callee of
a plain call.

What remains must be BEFORE to the letter. A word that is computed from `undef` could be read
differently for each half, so none may be. As in check_late_copies.py it is assumed and not
checked that what a load reads was written before, and that parameters and results are defined.

Anything unexpected is an error. This may refuse a right change, but not pass a wrong one.
"""
import re

from _ir_check_common import Refused, compare_files, refuse  # noqa: F401  (Refused is for callers)

ID = r"[A-Za-z0-9$_.-]+"
VALUE = re.compile(rf"  %({ID}) = (.*)")
DEFINED = re.compile(rf'  %({ID}|"[^"]*") = (.*)')
NAME = re.compile(rf"%({ID})")
OPERAND = re.compile(rf'%({ID}|"[^"]*")|"[^"]*"')
SYMBOL = re.compile(rf'@(?:({ID})|"([^"]*)")')
LABEL = re.compile(rf'({ID}|"[^"]*"):(?: .*)?')
QUOTED = re.compile(r'"[^"]*"')
ADDED = re.compile(r"(?:lshr|trunc|zext|shl nuw|or disjoint|extractvalue|insertvalue) .*")
RESULT = re.compile(r"(define internal (?:[a-z_0-9]+ )?)\{ i64 \} (@\"[^\"\\]+\")(\(.*)")
PLAIN_CALL = re.compile(r"((?:tail |notail )?call (?:[a-z_0-9]+ )?)\{ i64 \} (@\"[^\"\\]+\")(\(.*)")
SETTLED = re.compile(r"(?:freeze|load|(?:(?:tail|musttail|notail) )?call|invoke|alloca|cmpxchg|atomicrmw|landingpad) ")
ESCAPE = r"\\([0-9A-Fa-f]{2})"
WHOLE, SPLIT = "{ i64 }", "{ i32, i32 }"


def names_any(text, functions):
    """Whether the text has the name of one of the functions, which are in quotes, in any way to write it."""
    return any(f'@"{plain or re.sub(ESCAPE, lambda m: chr(int(m[1], 16)), quoted)}"' in functions
               for plain, quoted in SYMBOL.findall(text))


def hi(x):
    return f"(trunc i64 (lshr i64 {x}, 32) to i32)"


def lo(x):
    return f"(trunc i64 {x} to i32)"


def join(h, low):
    return f"(or disjoint i64 (shl nuw i64 (zext i32 {h} to i64), 32), (zext i32 {low} to i64))"


def incoming(text, kind):
    """The parts [(value, block)] of a phi, read by counting brackets."""
    start = f"phi {kind} "
    if not text.startswith(start):
        refuse("not a phi of " + kind, text)
    rest, parts = text[len(start):], []
    while True:
        end = rest.find(" ]")
        if not rest.startswith("[ ") or end < 0:
            refuse("a phi that cannot be read", text)
        value, comma, block = rest[2:end].rpartition(", ")
        if not comma or not re.fullmatch("%" + ID, block) or "[" in value or "]" in value:
            refuse("a phi that cannot be read", text)
        parts.append((value, block[1:]))
        rest = rest[end + 2:]
        if not rest:
            return parts
        if not rest.startswith(", "):
            refuse("a phi that cannot be read", text)
        rest = rest[2:]


def functions(lines):
    """[(first line or None, the lines after it)]: functions, and what is between them."""
    out, head, body = [], None, []
    for line in lines:
        if line.startswith("define "):
            if head is not None:
                refuse("a function within a function", line)
            out.append((None, body))
            head, body = line, []
            continue
        body.append(line)
        if head is not None and line == "}":
            out.append((head, body))
            head, body = None, []
    if head is not None:
        refuse("a function without an end", head)
    return [*out, (None, body)]


def computed(body):
    out = {}
    for line in body:
        if m := DEFINED.fullmatch(line):
            if m[1] in out:
                refuse("a value that is computed twice", line)
            out[m[1]] = m[2]
    return out


def undefined(values):
    """The values that are computed from undef, apart from what memory or a call returns."""
    readers, todo = {}, []
    for name, text in values.items():
        for operand in set(OPERAND.findall(text)):
            readers.setdefault(operand, []).append(name)
        if re.search(r"\bundef\b", QUOTED.sub("", text)):
            todo.append(name)
    found = set(todo)
    while todo:
        for name in readers.get(todo.pop(), ()):
            if name not in found and not SETTLED.match(values[name]):
                found.add(name)
                todo.append(name)
    return found


def check_function(head, old, new, changed, returns):
    """`changed`: the functions that return halves; `returns`: this is one. The number of phis split."""
    values, doubtful = computed(old), None
    added, joined = {}, set()
    everything = computed(new)

    def blocks(body):
        """The block of each value, and all labels. The first block may have none: it is called ''."""
        label, out, names = "", {}, set()
        for line in body:
            if m := LABEL.fullmatch(line):
                if m[1] in names:
                    refuse("a block that is there twice", line)
                label = m[1]
                names.add(label)
            elif m := VALUE.fullmatch(line):
                out[m[1]] = label
        return out, names

    was_in, labels = blocks(old)
    is_in, still = blocks(new)
    if labels != still:
        refuse("other blocks", head)
    for name, text in everything.items():
        if name.startswith("split."):
            added[name] = text
    depth = 0

    def written(name):
        """An added value, written out down to those of BEFORE."""
        nonlocal depth
        if name not in added:
            refuse(f"%{name} is not computed", head)
        text = added[name]
        if text.startswith("phi ") or PLAIN_CALL.sub("", text.replace(SPLIT, WHOLE)) == "":
            return "%" + name
        if not ADDED.fullmatch(text):
            refuse("an added instruction of another kind", text)
        depth += 1
        if depth > 40:
            refuse("added values that need each other", text)
        out = "(" + NAME.sub(lambda m: use(m[1]), text) + ")"
        depth -= 1
        return out

    def use(name):
        if not name.startswith("split."):
            return "%" + name
        if name.startswith("split.j"):
            joined.add(name[len("split.j"):])
            return "%" + name[len("split.j"):]
        return written(name)

    def original(text):
        return NAME.sub(lambda m: use(m[1]) if m[1].startswith("split.j") else m[0], text) if "%split" in text else text

    # Line by line: what is not added must be BEFORE, but for the calls and returns of `changed`.
    at, call = 0, None
    for line in new:
        m = VALUE.fullmatch(line)
        if m and m[1].startswith("split."):
            c = PLAIN_CALL.fullmatch(m[2].replace(SPLIT, WHOLE, 1))
            if c and SPLIT in m[2][:m[2].index("@")]:
                if call:
                    refuse("a call whose result is not put together", line)
                if names_any(c[3], changed):
                    refuse("a use of a function that returns halves", line)
                call = m[1], original(m[2].replace(SPLIT, WHOLE, 1)), c[2]
            elif not ADDED.fullmatch(m[2]) and not m[2].startswith("phi i32 "):
                refuse("an added instruction of another kind", line)
            continue
        if at == len(old):
            refuse("a line that is new or in another place", line)
        before = old[at]
        at += 1
        if call:
            name, text, callee = call
            call = None
            b = VALUE.fullmatch(before)
            if callee not in changed or not b or not m or b[1] != m[1] or b[2] != text:
                refuse("another call", before, line)
            first, second = (f"(extractvalue {SPLIT} %{name}, {i})" for i in (0, 1))
            want = f"insertvalue {WHOLE} poison, i64 {join(first, second)}, 0"
            if NAME.sub(lambda n: use(n[1]), m[2]) != want.replace("%" + name, use(name)):
                refuse("a result that is not put together from its halves", line)
        elif returns and before.startswith("  ret "):
            x = before[len(f"  ret {WHOLE} "):]
            got = line[len(f"  ret {SPLIT} "):]
            if not line.startswith(f"  ret {SPLIT} %split.") or not re.fullmatch("%" + ID, got):
                refuse("a return that is not split", line)
            if not before.startswith(f"  ret {WHOLE} ") or not re.fullmatch(rf"%{ID}|zeroinitializer|\{{ i64 -?[0-9]+ \}}", x):
                refuse("a return of something that is not known to be one word", before)
            doubtful = undefined(values) if doubtful is None else doubtful
            if x[1:] in doubtful:
                refuse("a result that may be undefined", before)
            word = f"(extractvalue {WHOLE} {x}, 0)"
            if use(got[1:]) != f"(insertvalue {SPLIT} (insertvalue {SPLIT} poison, i32 {hi(word)}, 0), i32 {lo(word)}, 1)":
                refuse("a return of something else than the halves", before, line)
        else:
            if original(line) != before:
                refuse("a line that is missing or different", before, line)
            # LLVM would not notice a call that expects another type.
            if names_any(line, changed):
                refuse("a use of a function that returns halves", line)
    if call or at != len(old):
        refuse("lines are missing at the end", old[min(at, len(old) - 1)])

    # The words that go through split phis; use() above finds more of them on the way.
    done = set()
    while todo := sorted(joined - done):
        for n in todo:
            done.add(n)
            m = re.fullmatch(rf"or disjoint i64 %(split\.{ID}), %(split\.{ID})", added.get("split.j" + n, ""))
            parts = m and [re.fullmatch(p, added.get(x, "")) for x, p in (
                (m[1], rf"shl nuw i64 %(split\.{ID}), 32"), (m[2], rf"zext i32 %(split\.{ID}) to i64"))]
            high = parts and parts[0] and re.fullmatch(rf"zext i32 %(split\.{ID}) to i64", added.get(parts[0][1], ""))
            if not high or not parts[1]:
                refuse(f"%split.j{n} is not put together from two halves", added.get("split.j" + n, "nothing"))
            if n not in values:
                refuse(f"%{n} is not in the function before", head)
            doubtful = undefined(values) if doubtful is None else doubtful
            before = incoming(values[n], "i64")
            for x, _ in before:
                if x[1:] in doubtful or not re.fullmatch(rf"%{ID}|-?[0-9]+", x):
                    refuse("a word that may be undefined", values[n])
            for name, half in ((high[1], hi), (parts[1][1], lo)):
                after = incoming(added.get(name, ""), "i32")
                if is_in[name] != was_in[n] or [b for _, b in after] != [b for _, b in before]:
                    refuse(f"%{name} is in another block or comes from other blocks", added[name])
                for (y, b), (x, _) in zip(after, before):
                    if not y.startswith("%split.") or is_in.get(y[1:]) != (b if b in labels else ""):
                        refuse(f"{y} is not computed in the block that it comes from", added[name])
                    if use(y[1:]) != half(x):
                        refuse(f"{y} is not half of {x}", added[name])
    return len(done)


def check(before, after):
    """Raises Refused, or returns how many phis are split, and how many functions return halves."""
    if "split." in QUOTED.sub("", before):
        refuse("the module already has names like those that are added")
    if any("%split" in q for q in QUOTED.findall(after)):
        refuse("an added name in quotes")
    old, new = (functions(text.split("\n")) for text in (before, after))
    if len(old) != len(new):
        refuse("another number of functions")
    changed = set()
    for (a, _), (b, _) in zip(old, new):
        if a != b:
            m = a and RESULT.fullmatch(a)
            if not m or b != f"{m[1]}{SPLIT} {m[2]}{m[3]}":
                refuse("another function", str(a), str(b))
            changed.add(m[2])
    phis = 0
    for (head, a), (still, b) in zip(old, new):
        if head is None:
            if a != b:
                refuse("a change outside of functions", *next(((x, y) for x, y in zip(a, b) if x != y), ("", "")))
            for line in b:
                if names_any(line, changed):
                    refuse("a use of a function that returns halves", line)
            continue
        if names_any(still.split("(", 1)[1], changed):
            refuse("a use of a function that returns halves", still)
        phis += check_function(head, a, b, changed, head != still)
    return phis, len(changed)


def main():
    compare_files(check, "{} phis split, {} functions return halves, all else as before")


if __name__ == "__main__":
    main()
