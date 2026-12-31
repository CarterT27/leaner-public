"""For build_optimized.py: whether fixed_tables.py only replaced addresses by equal ones.

This knows nothing of how the new text was made. Every address in a function is brought to a form
that does not depend on how it is written: a table's place, or another value, and what is added to
it. A table's place is either what the Vec in the_hc says, in the old text, or a symbol of
one_place.c, in the new one. Then both texts have to have the same instructions with the same
addresses, in the same order, and the new text no address of the segment gs in any other place than
that of a load, a store or a copy: what is stored is never one. The new text may promise less than the
old one with the flags of an address or the attributes of a copy's pointers, but not more. The new text
may also call a copy of a function, named .gs, with its first argument in the segment. The copy has to
have the same instructions as the function itself.

That a table stays at its place is not a matter of the new text, but it is what all this relies on. So
a function for one thread may not write to where a table's Vec has its pointer, in a block that can
run, with a store, an atomic operation or one of LLVM's functions for memory. The address may be
written in any way that adds up to the_hc and a number. What an index adds that is not a number is left
out: Blood has checked that it stays in its array. An address that was in memory or a number is not
followed. Only those in REPLACE write there: clear and reset_direct where the *_apart functions of
src/pages.blood say that the table has no place of its own, and placeholders for nodes without memory, of
which there are none after clear and in a new Hc. leaner_ready of one_place.c looks before each
declaration as well. What a function does that gets the Vec passed is not looked at: these are
nodes_apart, Vec.reserve after it in nodes_full, and those that only read.
"""
import re

from _ir_check_common import Refused

NAME = r"%[\w.]+"
GEP = re.compile(rf"  ({NAME}) = getelementptr ((?:inbounds )?(?:nuw )?)((?:\[(\d+) x i8\]|i8), (ptr(?: addrspace\(256\))?) "
                 rf"({NAME}|@[\w.]+), i64 (\S+))$")
POINTER = rf"ptr (addrspace\(256\) )?((?:align \d+ |[a-z_]+(?:\(\w+\))? )*)({NAME}|@[\w.]+)"
# What a copy's pointer may lose. Its alignment and anything else has to stay.
PROMISE = re.compile(r"(?:nonnull|noundef|dereferenceable\(\d+\)) ")
REPLACE = re.compile(r"\.Hc\.(?:clear|reset_direct|placeholders)\$")


def functions(text):
    found = {}
    rest = re.sub(r"^define [^@\n]*(@\"[^\"\n]+\"|@[\w.$]+)\(.*?^\}\n",
                  lambda m: found.setdefault(m[1], m[0]) and f"<{m[1]}>\n", text, flags=re.DOTALL | re.MULTILINE)
    if len(found) != len(re.findall(r"^define ", text, re.MULTILINE)):
        raise Refused("two functions have one name")
    return found, rest


def reached(body):
    """The blocks that can run, where a condition is known if it compares two numbers."""
    names = re.findall(r"^([\w.]+):", body, re.MULTILINE)
    parts = re.split(r"^[\w.]+:.*\n", body, flags=re.MULTILINE)
    if re.search(r'^"|^[\w.]*[$-][\w.$-]*:|label %(?![\w.]+(?![\w.$-]))', body, re.MULTILINE):
        raise Refused("a block with a name that cannot be read")
    # The first block has a number that is written nowhere, or a name of its own.
    first = names[0] if names and not re.search(r"^  ", parts[0], re.MULTILINE) else None
    follow = {}
    known = {v: (a != b) if op == "ne" else (a == b) for v, op, a, b in
             re.findall(rf"^  ({NAME}) = icmp (eq|ne) i64 (\d+), (\d+)$", body, re.MULTILINE)}
    for name, part in zip([None, *names], parts):
        jump = re.search(rf"^  br i1 ({NAME}), label %([\w.]+), label %([\w.]+)", part, re.MULTILINE)
        if jump and jump[1] in known:
            follow[name] = [jump[2] if known[jump[1]] else jump[3]]
        else:
            follow[name] = re.findall(r"label %([\w.]+)", part)
    seen, todo = {first}, [first]
    while todo:
        for name in follow[todo.pop()]:
            if name not in follow:
                raise Refused(f"no block {name}")
            if name not in seen:
                seen.add(name)
                todo.append(name)
    return seen, set(names)


def normal(body, fields, symbols, before=None, copies=(), parameter=None):
    """The instructions, without those that compute addresses, with each address written out, and for each
    pointer of a copy what is promised of it. `before` is the old text of the function, for the new one."""
    values, kinds, out, promises, new = {}, {parameter: 256}, [], [], before is not None
    flags = {(m[1], m[3]): set(m[2].split()) for m in map(GEP.match, (before or "").split("\n")) if m}

    def term(v):
        return values.get(v, (v, (), 0))

    def add(at, size, index):
        base, terms, plus = at
        if re.fullmatch(r"-?\d+", index):
            return base, terms, plus + size * int(index)
        if not re.fullmatch(NAME, index):
            raise Refused(f"index {index}")
        return base, (*terms, (size, index)), plus

    def written(v, segment):
        base, terms, plus = term(v)
        if (kinds.get(v, 0) == 256) != segment:
            raise Refused(f"{v} is used in the wrong address space")
        return f"<{base} {terms} {plus}>".replace("%", "value ") # so that it is not taken for one again

    # A phi of nothing but one table's place is that, too. What it gets may come further down.
    simple, found = {}, {}
    for v, base, plus in re.findall(rf"^  ({NAME}) = getelementptr (?:inbounds )?(?:nuw )?i8, ptr (@[\w.]+), i64 (\d+)$", body, re.MULTILINE):
        if base == "@the_hc" and int(plus) in fields:
            simple[v] = fields[int(plus)]
        elif new and base in symbols and not symbols[base][1] and plus == "0":
            found[v] = symbols[base][0]
    for v, at in re.findall(rf"^  ({NAME}) = load ptr, ptr ({NAME}), align 8", body, re.MULTILINE):
        if at in simple:
            found[v] = simple[at]
    phis = []
    if found or simple:
        seen, named = reached(body)
        phis = [(v, [x for x, block in re.findall(r"\[ ([^,\]]+), %([\w.]+) \]", rest) if block in seen or block not in named])
                for v, rest in re.findall(rf"^  ({NAME}) = phi ptr (.*)$", body, re.MULTILINE)]
    size = -1
    while size != len(found):
        size = len(found)
        for v, sources in phis:
            tables = {found.get(x) for x in sources}
            if len(tables) == 1 and None not in tables:
                found[v] = tables.pop()
    for v, _ in phis:
        if v in found:
            values[v] = (("table", found[v]), (), 0)

    # What is used further up than it is computed, as in a phi, has only its name there. So what these
    # addresses are comes at the end.
    early = set()
    for line in body.split("\n"):
        if not line.startswith("  "):
            out.append(line)
            continue
        early.update(v for v in re.findall(NAME, line.split(" = ", 1)[-1]) if v not in values)
        if m := GEP.match(line):
            name, size, space, base, index = m[1], int(m[4] or 1), m[5], m[6], m[7]
            if new and not set(m[2].split()) <= flags.get((name, m[3]), set()):
                raise Refused(f"a promise that the old text does not make: {line.strip()[:100]}")
            if name in values:
                raise Refused(f"{name} is defined twice")
            segment = space != "ptr"
            if base in symbols:
                table, in_segment = symbols[base]
                if not new or segment != in_segment:
                    raise Refused(f"{base} is used in the wrong place")
                at = (("table", table), (), 0)
            elif segment != (kinds.get(base, 0) == 256):
                raise Refused(f"{base} is used in the wrong address space")
            else:
                at = term(base)
            values[name] = add(at, size, index)
            kinds[name] = 256 if segment else 0
            continue
        if "addrspace" in line and not new:
            raise Refused("the old text has an address space already")
        m = re.match(rf"  ({NAME}) = load ptr, ptr ({NAME}), align 8", line)
        if m:
            base, terms, plus = term(m[2])
            if base == "@the_hc" and not terms and plus in fields:
                values[m[1]] = (("table", fields[plus]), (), 0)
                continue
        # A copy of a function stands for that. It only differs in where its first argument is.
        m = re.match(rf'(  [^@]*call fastcc [^@]*@"[^"]+)\.gs"\(ptr addrspace\(256\) ({NAME}), ', line)
        if m and new:
            if m[1].split("@", 1)[1] + '"' not in copies:
                raise Refused(f"a call of something unknown: {line.strip()[:100]}")
            line = f'{m[1]}"(ptr {written(m[2], True)}, {line[m.end():]}'
        # Only these may have an address of the segment, and there it has to say so: a copy for either
        # pointer, and a load or a store as the last operand, which is where it goes.
        if m := re.match(rf"(  (?:tail )?call void @llvm\.memcpy)(?:\.p\d+)+\.i64\({POINTER}, {POINTER}(?=, i64 )", line):
            pointers = []
            for segment, attributes, v in (m.groups()[1:4], m.groups()[4:]):
                promises.append(set(PROMISE.findall(attributes)))
                pointers.append(f"ptr {PROMISE.sub('', attributes)}{written(v, True) if segment else v}")
            line = f"{m[1]}({pointers[0]}, {pointers[1]}{line[m.end():]}"
        elif m := re.match(rf"(  (?:{NAME} = load [^,]+|store .+), )ptr addrspace\(256\) ({NAME})(?=, align \d+(?:, !|$))", line):
            line = f"{m[1]}ptr {written(m[2], True)}{line[m.end():]}"
        if "addrspace" in line:
            raise Refused(f"an address space in: {line.strip()[:100]}")
        if m := re.match(rf"  ({NAME}) = phi ptr (.*)$", line):
            # Each that is a table's place stands for it, before or behind the load of that.
            line = f"  {m[1]} = phi ptr " + re.sub(rf"\[ ({NAME}),", lambda m: f"[ table {found[m[1]]}," if m[1] in found else m[0], m[2])
            line = re.sub(rf"(?<=\[ ){NAME}(?=,)", lambda m: written(m[0], False) if m[0] in values else m[0], line)
            out.append(line)
            continue
        line = re.sub(rf"(?<![\w.]){NAME}", lambda m: written(m[0], False) if m[0] in values or m[0] in kinds else m[0], line)
        for symbol in symbols:
            if re.search(rf"{re.escape(symbol)}(?![\w.])", line):
                raise Refused(f"{symbol} in: {line.strip()[:100]}")
        out.append(line)
    for v in sorted(early & values.keys()):
        if kinds.get(v, 0) == 256:
            raise Refused(f"{v} is in the segment and used before it is computed")
        out.append(f"{v[1:]} is {written(v, False)}")
    return out, promises


def operands(text):
    """The parts of the text between commas that are in no brackets, up to a bracket that ends a list around it."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c in ")]}>" and not depth:
            return [*parts, text[start:i].strip()]
        depth += (c in "([{<") - (c in ")]}>")
        if c == "," and not depth:
            parts.append(text[start:i].strip())
            start = i + 1
    return [*parts, text[start:].strip()]


def width(value):
    """How many bytes a value has that is written with its type, or more than any if that cannot be told."""
    if m := re.match(r"i(\d+)\b", value):
        return (int(m[1]) + 7) // 8
    if m := re.match(r"[<\[](\d+) x (.*)", value):
        return int(m[1]) * width(m[2])
    return next((n for kind, n in (("ptr ", 8), ("double ", 8), ("float ", 4)) if value.startswith(kind)), 1 << 64)


def in_the_hc(text, places):
    """How far behind the start of the_hc the address may be that this names or computes: none if it is in
    something else. `places` has the same for names."""
    if m := re.search(r"\bgetelementptr (?:inbounds |nusw |nuw |inrange\([^)]*\) )*\(?(.*)", text):
        kind, base, *indices = operands(m[1])
        starts = in_the_hc(base, places)
        size = re.fullmatch(r"\[(\d+) x i8\]|i8", kind)
        index = re.fullmatch(rf"i\d+ (?:(-?\d+)|{NAME})", indices[0]) if len(indices) == 1 else None
        if starts and not (size and index) or "@the_hc" in text and text.startswith(("phi ", "select ")):
            raise Refused(f"an address in the_hc that cannot be read: {text[:100]}")
        return {at + int(size[1] or 1) * int(index[1] or 0) for at in starts}
    return set().union(*(places.get(x, ()) for x in re.findall(rf"{NAME}|@[\w.]+", text)))


def places_in_the_hc(body):
    """The values that in_the_hc finds a place for."""
    places, more = {"@the_hc": {0}}, True
    made = re.findall(rf"^  ({NAME}) = ((?:getelementptr|phi ptr|select|freeze ptr) .*)$", body, re.MULTILINE)
    while more:
        more = False
        for v, text in made:
            if not (found := in_the_hc(text, places)) <= places.get(v, set()):
                places[v] = found
                more = True
            if len(found) > 100:
                raise Refused(f"{v} goes through the_hc in a loop")
    return places


def written_to(line):
    """The pointer that the instruction writes to and how many bytes, or None if it is of another kind."""
    if m := re.match(r"  store (?:atomic |volatile )*(.*)", line):
        value, pointer, *_ = operands(m[1])
    elif m := re.match(rf"  {NAME} = (?:atomicrmw (?:volatile )?\w+|cmpxchg (?:weak )?(?:volatile )?) *(ptr .*)", line):
        pointer, value, *_ = operands(m[1])
    elif m := re.search(r"\bcall [^@]*@llvm\.masked\.store\.[\w.]*\((.*)", line):
        value, pointer, *_ = operands(m[1])
    elif m := re.search(r"\bcall [^@]*@llvm\.mem(?:cpy|move|set)\.[\w.]*\((.*)", line):
        pointer, _, count, *_ = operands(m[1])
        return pointer, int(count[4:]) if re.fullmatch(r"i64 \d+", count) else 1 << 64
    else:
        return None
    return pointer, width(value)


def moved(name, body, fields):
    """Raises Refused if the function writes to where a table is, in a block that can run."""
    if REPLACE.search(name) or "@the_hc" not in body:
        return
    (seen, _), places, block = reached(body), places_in_the_hc(body), None
    for line in body.split("\n"):
        if m := re.match(r"([\w.]+):", line):
            block = m[1]
        elif block in seen and (write := written_to(line)):
            for start in in_the_hc(write[0], places):
                if any(start < at + 8 and at < start + write[1] for at in fields):
                    raise Refused(f"{name} moves a table: {line.strip()[:100]}")


def check(old, new, low, segment):
    """low and segment: symbol -> where the Vec of the table is in an Hc. Returns how many functions
    are different and how many instructions use the segment."""
    fields = {at: n for n, at in enumerate([*low.values(), *segment.values()])}
    if len(fields) != len(low) + len(segment):
        raise Refused("two tables at one place")
    symbols = {f"@{s}": (n, s in segment) for n, s in enumerate([*low, *segment])}
    if any(re.search(rf"{re.escape(s)}(?![\w.])", old) for s in symbols):
        raise Refused("the old text has the symbols already")
    (before, rest), (after, others) = functions(old), functions(new)
    copies = {}
    for name in [n for n in after if n.endswith('.gs"')]:
        body, whole = after.pop(name), name[:-4] + '"'
        if whole not in before:
            raise Refused(f"{name} is a copy of nothing")
        head, rest_of_it = body.split("\n", 1)
        head = head.replace(name + "(ptr addrspace(256) ", whole + "(ptr ", 1)
        old_head, old_rest = before[whole].split("\n", 1)
        if head != re.sub(r" !guid !\d+", "", old_head) or "addrspace" in head or not re.search(rf"{re.escape(whole)}\(ptr [^,]*%0,", head):
            raise Refused(f"{name} has other parameters than its original")
        old_lines, promised = normal(old_rest, {}, {})
        new_lines, promises = normal(rest_of_it, {}, {}, old_rest, parameter="%0")
        # A use of the parameter alone is written out in one of them only.
        old_lines = [re.sub(r"(?<![\w.])%0(?![\w.])", "<value 0 () 0>", x) for x in old_lines]
        if old_lines != new_lines or not all(map(set.issubset, promises, promised)):
            raise Refused(f"{name} does something else than its original")
        copies["@" + whole.split("@", 1)[-1]] = name
        others = others.replace(f"<{name}>\n", "", 1)
    if list(before) != list(after):
        raise Refused("there are other functions, or another order")
    # Outside of functions there may only be the new symbols and declarations.
    added = {f"{s} = external dso_local {'addrspace(256) ' if seg else ''}global [0 x i8], align 16"
             for s, (_, seg) in symbols.items()}
    lines, extra = rest.split("\n"), []
    i = 0
    for line in others.split("\n"):
        if i < len(lines) and line == lines[i]:
            i += 1
        else:
            extra.append(line)
    declared = re.compile(r"declare void @llvm\.memcpy\.p(0|256)\.p(0|256)\.i64\((ptr[^,]*), (ptr[^,]*), i64, i1\)")
    for line in extra:
        if not line or line in added:
            added.discard(line)
            continue
        m = declared.fullmatch(line)
        if not m or any((s == "256") != (p == "ptr addrspace(256)") for s, p in ((m[1], m[3]), (m[2], m[4]))):
            raise Refused(f"new outside of functions: {line[:100]}")
    if i != len(lines) or added:
        raise Refused("something outside of functions is gone")
    for name, body in before.items():
        if name.endswith('.one"'):
            moved(name, body, fields)
    changed = uses = 0
    for name, body in before.items():
        if body == after[name]:
            continue
        if not name.endswith('.one"'):
            raise Refused(f"{name} is not for one thread but changed")
        a, promised = normal(body, fields, symbols)
        b, promises = normal(after[name], fields, symbols, body, {c[1:] for c in copies})
        for x, y in zip(a, b):
            if x != y:
                raise Refused(f"{name}: {y.strip()[:150]} in place of {x.strip()[:150]}")
        if len(a) != len(b):
            raise Refused(f"{name} has {len(b)} instructions in place of {len(a)}")
        if not all(map(set.issubset, promises, promised)):
            raise Refused(f"{name} has a copy that promises more than before")
        changed += 1
        uses += len(re.findall(r"^  (?:%\S+ = load |store |(?:tail )?call void @llvm\.memcpy)[^\n]*addrspace\(256\)", after[name], re.MULTILINE))
    return changed, uses
