/* Linked into the optimised build only, see use_fast_parser in build_optimized.py.

   Reads the common lines of an export as src/parser.blood does: only those that are written exactly
   as lean4export writes them,

     {"app":{"arg":A,"fn":F},"ie":I}
     {"ie":I,"lam":{"binderInfo":"default","body":B,"name":N,"type":T}}
     {"forallE":{"binderInfo":"default","body":B,"name":N,"type":T},"ie":I}
     {"const":{"name":N,"us":[U,...]},"ie":I}
     {"ie":I,"letE":{"body":B,"name":N,"nondep":false,"type":T,"value":V}}
     {"ie":I,"proj":{"idx":X,"struct":E,"typeName":N}}
     {"in":I,"str":{"pre":P,"str":"S"}} and {"in":I,"num":{"i":N,"pre":P}}
     {"thm":{"all":[N],"levelParams":[N,...],"name":N,"type":T,"value":V}} and the same for "def"

   and whose parts come before them. It stops at the first other line, having changed nothing
   for it, and src/parser.blood goes on there. So what is accepted and every error message stay as
   they are, whatever this file does not know. It also leaves names with an escape or that may be there
   already, and any line for which a table would have to grow.

   The tables are as src/parser.blood makes them but for two things. An application has neither its head,
   the number of its arguments, nor the variable that its argument is: hc2.c does not look, hc.blood
   takes 0 for not known, and add_spines of parser.blood makes up for it where hc.blood has to do
   everything. And the text of a name above 23 bytes is for the caller to put in place, see `longs`.

   Applications and binders are nine of ten lines. There are three ways to read their text: with
   AVX-512 VBMI, with AVX2, and byte by byte, which is the reference for the tests. What they find
   goes to app_node and binder_node, which know nothing of the text; only the asm that Clang gets with
   AVX-512, see APP_PAIRS, does what both do by itself. The other lines have one
   reader, made of a few small functions that exist with and without vectors, and with AVX-512 another one
   for the most common constants and names. READER chooses, and by default the instructions that
   Clang may use do.

   Nothing here asks for memory. The caller has made room for all ids below `limit`, and a Vec is
   only filled up to its capacity. */

#include <stdint.h>
#include <string.h>

#define SCALAR 0
#define AVX2 1
#define AVX512 2
#ifndef READER
#if defined(__AVX512VBMI__) && defined(__AVX512VL__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#define READER AVX512
#elif defined(__AVX2__) && defined(__BMI2__)
#define READER AVX2
#else
#define READER SCALAR
#endif
#endif
#if READER != SCALAR
#include <immintrin.h>
#endif

#define INLINE static inline __attribute__((always_inline))
#define SLOW static __attribute__((noinline))
#define COLD static __attribute__((noinline, cold))
/* A call to this costs its caller no register, and so nothing where it is not made. It must not use vectors, as Clang
   would clear the upper halves of the caller's at its end, and must call nothing that is not inlined, which is what
   the warning is about. test_fast_reader.py looks whether both are so. */
#if defined(PLAIN_C) || !defined(__clang__) /* GCC allows that only without vectors in the whole file */
#define KEEPS COLD
#else
#define KEEPS static __attribute__((noinline, cold, no_caller_saved_registers))
#pragma clang diagnostic ignored "-Wexcessive-regsave"
#endif
#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

/* ------------------------------------------------------------------ what src/ also has */

typedef struct { /* types.blood */
    u64 info;
    u32 raw_range, a, b, c, d;
    u8 arg, flags, tag, shared;
} ExprNode;
_Static_assert(sizeof(ExprNode) == 32 && __builtin_offsetof(ExprNode, a) == 12 && __builtin_offsetof(ExprNode, d) == 24
               && __builtin_offsetof(ExprNode, arg) == 28 && __builtin_offsetof(ExprNode, flags) == 29
               && __builtin_offsetof(ExprNode, tag) == 30 && __builtin_offsetof(ExprNode, shared) == 31, "ExprNode");

typedef struct { /* an entry of the table of first copies, COPY_* in parser.blood */
    u64 left, right, key;
    u32 id, more;
} Copy;
_Static_assert(sizeof(Copy) == 32, "COPY_WORDS");

typedef struct { /* NextLine in parser.blood */
    u64 at; /* where the line begins, less 18 */
    u64 id, ten, hundred, end;
    u8 tail[32];
    u64 done;
} NextLine;

typedef struct { /* FastRun in parser.blood */
    u64 width; /* digits of the line's own id */
    u64 names; /* how many are defined */
    u64 linked; /* entries used of `copies` */
    u64 lines; /* how many lines there were without an expression */
    u32 block_order; /* of the next declaration */
    u32 last_root; /* in env.known */
    u64 all_roots; /* whether it has all names without a prefix that it looks for */
    u64 limit; /* up to here there are places for the expressions, and room in `copies` */
    u64 longs; /* how many names `longs` got */
} FastRun;

typedef struct { void *at; u64 len, cap; } Vec; /* Blood's */
typedef struct { Vec slots; u64 count; } NameSet; /* parser.blood */
typedef struct { u64 id, digits, one, end, care, width; } NextName; /* parser.blood */
typedef struct { u32 pre, last; } Name; /* NameNode in types.blood */
typedef struct { u8 tag, has_param; u32 a, b; u64 hash; } Level; /* LevelNode in types.blood */
typedef struct { /* DeclEntry in env.blood */
    u32 name, lparams_off, lparams_len, type_expr, value_expr, hint_height, aux_idx, block_order;
    u8 kind, hint_kind, safety, quot_kind;
} Decl;
_Static_assert(sizeof(Level) == 24 && __builtin_offsetof(Level, has_param) == 1 && __builtin_offsetof(Level, a) == 4
               && __builtin_offsetof(Level, b) == 8 && __builtin_offsetof(Level, hash) == 16, "LevelNode");
_Static_assert(sizeof(Decl) == 36, "DeclEntry");
/* A `str` of less than 24 bytes is in its own place: the text, zeros, and in the last byte the length + 128. */
typedef struct { u8 text[24]; } Str;
#define SHORT_STR 24

enum { CONST = 3, APP = 4, LAM = 5, FORALL = 6, LET = 7, PROJ = 11 };
enum { HAS_FVAR = 4, HAS_PARAM_UNIV = 8 };
#define ID_STEP 4u
#define NONE 0xffffffffu
#define SHARED_NEW 0xfcu
#define ODD (1ull << 63)
#define MANY (1ull << 62)
#define FV_ALL (MANY - 1)
#define KIND_LAM 1u
#define KIND_ALL 2u
#define KIND_PROJ 3u
#define MAX_NAME_DIGITS 7
#define NONDEP 16u /* FLAG_NONDEP */
#define NAME_SMALL (1ull << 30)
enum { DEF = 1, THM = 3, HINT_OPAQUE = 0, HINT_ABBREV = 1, HINT_REGULAR = 2 };

/* The last word of a node: arg, flags, tag and shared. */
#define WORD(tag, flags) ((u32)(tag) << 16 | (u32)(flags) << 8 | SHARED_NEW << 24)

/* ------------------------------------------------------------------ making the nodes */

typedef struct {
    u8 *xs;     /* the expressions; an id is its place times 4, so 8 * id is the distance */
    u8 *copies;
    u64 beyond; /* the bits of a key that do not say which place of `copies` is its first */
} Tables; /* passed as it is, so that no store can be taken for one to these */

typedef struct {
    Tables t;
    u32 *odd; /* the expressions with that mark */
    u64 odd_count, odd_len;
    /* The last id that a part can have, which is that before the line's own, and what it is after the last line of ten,
       of a hundred and of those that NextLine.tail can be counted for. More are read after the last of these, up to `limit`. */
    u64 before, stop, hundred, full, limit;
    u32 *longs; /* a name that is not a short Str: its place in `strs`, how long it is, and where in the text in two words */
    u64 longs_count, longs_len;
    const u8 *text;
    /* For the other lines, where the tables of theirs are and how much is in them. As none of them gets another
       place here, it is enough to say at the end how long they are. */
#if READER != AVX512
    NextName due; /* due.width is 0 if the reader has to leave names. Its id and digits are only right at the end */
    u8 due_text[16], due_care[16]; /* what the line of the name that is due begins with, its digits from byte 6 on, and which of these bytes count */
#endif
    u64 names; /* how many are defined, which is the id of the next one */
    u64 names_full; /* at so many names one of their tables is full */
    u64 *slots, mask;
    Name *name_at;
    Str *str_at;
    Vec *nums, *lparams, *by_name;
    const Level *levels;
    u32 *us, *decl_names;
    Decl *decls;
    u64 us_len, us_cap, levels_known, decls_full;
    u32 strs_len, roots, all_roots, decls_len, names_len, block_order; /* names_len is of decl_names */
} Out;

INLINE ExprNode *node_at(Tables t, u64 id) { return (ExprNode *)(t.xs + id * 8); }

__attribute__((unused)) INLINE u32 word_of(const ExprNode *n) { u32 w; memcpy(&w, &n->arg, 4); return w; }
INLINE void set_word(ExprNode *n, u32 w) { memcpy(&n->arg, &w, 4); }

INLINE u64 hidden(u64 x) { __asm__("" : "+r"(x)); return x; }

/* Three small things done to the node of an id, right in memory. In C, Clang computes the address of the
   node first and loads what it compares, or keeps what it has just written, which takes more. */
#if READER != SCALAR && !defined(PLAIN_C)
#define AT_ID "(%[xs],%[id],8)"
/* Notes one more use: the lowest bit comes up with the second one, and stays. */
INLINE void mark_part(Tables t, u64 id) {
    __asm__("sarb 31" AT_ID : "+m"(node_at(t, id)->shared) : [xs] "r"(t.xs), [id] "r"(id) : "cc");
}
/* Whether the first expression like `id` is `before`. */
INLINE int first_is(Tables t, u64 id, u32 before) {
    int is;
    __asm__("cmpl %[before], 24" AT_ID : "=@cce"(is) : [before] "r"(before), [xs] "r"(t.xs), [id] "r"(id), "m"(node_at(t, id)->d));
    return is;
}
/* Whether the expression after `id` has ODD. That is not taken for known then. */
INLINE int next_is_odd(Tables t, u64 id) {
    int is;
    __asm__("cmpb $0, 39" AT_ID : "=@ccs"(is), "+m"(node_at(t, id)[1].info) : [xs] "r"(t.xs), [id] "r"(id));
    return is;
}
/* Whether it has one of the two bits above those of the variables. */
__attribute__((unused)) INLINE int next_has_top(Tables t, u64 id) {
    int is;
    __asm__("cmpb $63, 39" AT_ID : "=@cca"(is), "+m"(node_at(t, id)[1].info) : [xs] "r"(t.xs), [id] "r"(id));
    return is;
}
INLINE void set_next_first(Tables t, u64 id, u32 d) {
    __asm__("movl %[d], 56" AT_ID : "=m"(node_at(t, id)[1].d) : [d] "r"(d), [xs] "r"(t.xs), [id] "r"(id));
}
#undef AT_ID
#else
INLINE void set_next_first(Tables t, u64 id, u32 d) { node_at(t, id)[1].d = d; }
INLINE void mark_part(Tables t, u64 id) { ExprNode *n = node_at(t, id); n->shared = (u8)((int8_t)n->shared >> 1); }
INLINE int first_is(Tables t, u64 id, u32 before) { return node_at(t, id)->d == before; }
INLINE int next_is_odd(Tables t, u64 id) { return (int64_t)node_at(t, id)[1].info < 0; }
__attribute__((unused)) INLINE int next_has_top(Tables t, u64 id) { return node_at(t, id)[1].info >> 62 != 0; }
#endif

/* gather_bits of parser.blood. */
INLINE u64 gather_bits(u64 x, u64 m) {
#if READER != SCALAR
    return _pext_u64(x, m);
#else
    u64 out = 0;
    for (u32 n = 0; m; m &= m - 1) out |= (x >> __builtin_ctzll(m) & 1) << n++;
    return out;
#endif
}

/* The same for what the expression after `before` has together. */
INLINE u64 gather_next(Tables t, u64 before, u64 x) {
#if READER != SCALAR && !defined(PLAIN_C)
    u64 out;
    __asm__("pextq 32(%[xs],%[id],8), %[x], %[out]" : [out] "=r"(out) : [x] "r"(x), [xs] "r"(t.xs), [id] "r"(before), "m"(node_at(t, before)[1].info));
    return out;
#else
    return gather_bits(x, node_at(t, before)[1].info);
#endif
}

INLINE u32 loaded_range(const ExprNode *n) {
    if (n->raw_range) return n->raw_range;
    u64 m = n->info & FV_ALL;
    return m ? 64 - (u32)__builtin_clzll(m) : 0;
}

/* As in parser.blood: the variables of a body for the binder around it, and those of an expression that has MANY. */
INLINE u64 under_binder(u64 m) { return (m & FV_ALL) >> 1 | (m & MANY); }
INLINE u64 many_below(u32 range) { return MANY | (range >= 62 ? FV_ALL : (1ull << range) - 1); }

/* Entries used of `copies` in this call. In Out it would take a register from the loops, and with that 2% of all this.
   Only the thread that has `taken` uses it. */
static u64 linked;

/* find_behind of parser.blood: only the expression after the later part can be a copy of the one after `before`
   that the table does not have. NONE if it is none. */
INLINE u32 find_behind(Tables t, u64 before, u32 a, u32 b, u32 kind, u32 own, const Copy *c, const int earlier) {
    /* A variable is NONE, which is -1 here, and goes before expression 0. */
    const u32 n = ((u32)((int32_t)a > (int32_t)b ? a : b) + ID_STEP) & -ID_STEP;
    if (earlier && n > (u32)before) __builtin_unreachable(); /* both are before `before` */
    if (n > (u32)before) return NONE;
    const ExprNode *e = node_at(t, n);
    if (e->tag != (kind == 0 ? APP : kind == KIND_LAM ? LAM : FORALL)) return NONE;
    const ExprNode *x = node_at(t, kind == 0 ? e->a : e->b);
    if (x->d != a) return NONE;
    const ExprNode *y = node_at(t, kind == 0 ? e->b : e->c);
    if (y->d != b) return NONE;
    u64 l = x->info, r = y->info, m = l | r;
    if ((int64_t)m < 0) return NONE;
    if (kind) {
        if ((r & 1) != own) return NONE;
        r >>= 1;
        m = l | r;
    }
    if (gather_bits(l, m) != c->left || gather_bits(r, m) != c->right) return NONE;
    return n;
}

/* copy_key of parser.blood: tells apart all pairs of parts, of which each is an id below 2^30 or NONE, which is -1 here, but for
   its two lowest bits. It is not 0 for any, as in a free place. */
#define KEY_BY 1540483477 /* above 2^30 + 8, and an immediate */
#define KEY_FROM 8
#define COPY_IDS (1u << 28) /* as in parser.blood. No more expressions than that, or keys could be the same */
INLINE u64 copy_key(u32 a, u32 b) { return (u64)((int64_t)(int32_t)a * KEY_BY + (int32_t)b + KEY_FROM); }
/* Places are at multiples of 4 here, as ids are. */
INLINE Copy *copy_at(Tables t, u64 at) { return (Copy *)(t.copies + at * 8); }
INLINE u64 first_place(Tables t, u64 key) { return key & ~t.beyond; }
INLINE u64 next_place(Tables t, u64 at) { return (at + 4) & ~t.beyond; }

/* Fills the free place `c`, and sets `d` of the expression after `before` to the first one with these parts, where it is another. */
INLINE void put_copy(Tables t, Copy *c, u64 before, u32 a, u32 b, u32 kind, u32 own, u64 key, u64 left, u64 right, const int earlier) {
    linked++;
    c->left = left;
    c->right = right;
    c->key = key;
#if READER == AVX2
    __asm__("" : "+m"(*c)); /* find_behind reads `left` and `right` again, or Clang has too few registers there */
#endif
    const u32 first = find_behind(t, before, a, b, kind, own, c, earlier);
    if (first == NONE) { c->id = (u32)before + ID_STEP; return; }
    c->id = first;
    set_next_first(t, before, first);
}

/* find_first of parser.blood. */
INLINE void find_first(Tables t, u32 *d, u32 id, u32 a, u32 b, u32 kind, u32 own, u64 l, u64 r) {
    const u64 left = gather_bits(l, l | r), right = gather_bits(r, l | r), key = copy_key(a ^ kind, b ^ own);
    for (u64 at = first_place(t, key);; at = next_place(t, at)) {
        Copy *c = copy_at(t, at);
        if (c->id == 0) { put_copy(t, c, id - ID_STEP, a, b, kind, own, key, left, right, 0); return; }
        if (c->key == key && c->left == left && c->right == right) { *d = c->id; return; }
    }
}

/* Keeps the way to the next place out of the common one. For AVX-512 Clang has enough registers, and is better without. */
#if READER == AVX2
#define HOPED(x, much) __builtin_expect_with_probability(!!(x), 1, much)
#else
#define HOPED(x, much) (x)
#endif

/* Sets `d` of the new expression after `before` if that is a copy. `a` and `b` say the same of its parts, and
   `l` and `r` are their variables, which its `info` has together. */
INLINE void find_copy(Tables t, u64 before, u32 a, u32 b, u32 kind, u32 own, u64 l, u64 r) {
    const u64 key = copy_key(a ^ kind, b ^ own), left = gather_next(t, before, l), right = gather_next(t, before, r);
    for (u64 at = first_place(t, key);; at = next_place(t, at)) {
        Copy *c = copy_at(t, at);
        if (HOPED(c->key == key, 0.75) && HOPED(c->left == left, 1) && HOPED(c->right == right, 1)) { set_next_first(t, before, c->id); return; }
        if (HOPED(c->id == 0, 0.75)) {
            before = hidden(before); /* or Clang has the next addresses ready before it needs them */
            put_copy(t, c, before, a, b, kind, own, key, left, right, 1);
            return;
        }
    }
}

/* Sets `d` of the expression after `before`, whose parts are `x` and `y` and which has itself there. If a
   part is new and comes right before it, it is new. */
INLINE void look_up(Tables t, u64 before, u32 kind, u64 x, u64 y) {
    /* The one that is so more often goes first. */
    if (first_is(t, kind ? y : x, (u32)before) || first_is(t, kind ? x : y, (u32)before)) return;
    x = hidden(x), y = hidden(y);
    const ExprNode *p = node_at(t, x), *q = node_at(t, y);
    u64 r = q->info;
    find_copy(t, before, p->d, q->d, kind, kind ? r & 1 : 0, p->info, kind ? r >> 1 : r);
}

/* index_other and index_expr of parser.blood for an application or a binder with a part that has
   ODD: it may have a variable above 61, or is a `let`. */
KEEPS void odd_node(Out *o, u32 id, u32 tag, u32 info, u32 name, u32 x, u32 y) {
    Tables t = o->t;
    ExprNode *e = node_at(t, id), *p = node_at(t, x), *q = node_at(t, y);
    int is_app = tag == APP;
    u32 rx = loaded_range(p), ry = loaded_range(q);
    if (!is_app && ry) ry--;
    const u32 range = rx > ry ? rx : ry;
    e->raw_range = range;
    u32 flags = ((p->flags | q->flags) & (HAS_FVAR | HAS_PARAM_UNIV)) | info;
    u32 own = 0;
    mark_part(t, x);
    mark_part(t, y);
    u64 l = p->info & (FV_ALL | MANY), r = q->info & (FV_ALL | MANY);
    if (is_app) {
        e->a = x;
        e->b = y;
    } else {
        e->a = name;
        e->b = x;
        e->c = y;
        own = r & 1;
        r = under_binder(r);
    }
    u64 m = l | r;
    if (range == 0) m = 0;
    else if (m & MANY) m = many_below(range);
    e->d = id;
    if (!(m & MANY)) { /* m may be less than l | r: 0 if a part has MANY and yet no variable */
        u32 a = p->tag == LET ? x : p->d, b = q->tag == LET ? y : q->d;
        find_first(t, &e->d, id, a, b, is_app ? 0 : tag == LAM ? KIND_LAM : KIND_ALL, own, l & m, r & m);
    }
    set_word(e, WORD(tag, flags));
    e->info = m & MANY ? m | ODD : m;
    if (m & MANY) o->odd[o->odd_count++] = id / ID_STEP;
}

/* What is left to do for expression `before` + ID_STEP, whose node is complete but for `d`, where it
   has itself: `f` and `a` are its parts. */
__attribute__((unused)) INLINE void finish_app(Out *o, Tables t, u64 before, u32 f, u32 a) {
    if (unlikely(next_is_odd(t, before))) {
        odd_node(o, (u32)before + ID_STEP, APP, 0, 0, f, a);
        return;
    }
    mark_part(t, f);
    mark_part(t, a);
    look_up(t, before, 0, f, a);
}

/* What odd_node does for an application if a part has MANY, which is so for most that have ODD: there is no copy to look for. Its node
   is complete but for the variables. Returns 0 if they have none after all. */
__attribute__((unused)) INLINE int many_app(Out *o, Tables t, u64 before, ExprNode *e, const ExprNode *p, const ExprNode *q) {
    const u32 rp = loaded_range(p), rq = loaded_range(q), range = rp > rq ? rp : rq;
    if (!range) return 0;
    e->raw_range = range;
    e->info = ODD | many_below(range);
    mark_part(t, e->a);
    mark_part(t, e->b);
    o->odd[o->odd_count++] = (u32)before / ID_STEP + 1;
    return 1;
}

/* The same with the variables, the flags and the last word to do as well. */
__attribute__((unused)) INLINE void app_again(Out *o, Tables t, u64 before) {
    ExprNode *e = node_at(t, before) + 1, *p = node_at(t, e->a), *q = node_at(t, e->b);
    e->info = p->info | q->info;
    set_word(e, ((word_of(p) | word_of(q)) & (HAS_FVAR | HAS_PARAM_UNIV) << 8) | WORD(APP, 0));
#if READER != SCALAR
    if (e->info & MANY && many_app(o, t, before, e, p, q)) return;
#endif
    finish_app(o, t, before, e->a, e->b);
}

/* Makes expression `before` + ID_STEP, whose place is zero but for fields that this sets: the application
   of `f` to `a`. Both come before it. To keep applications or binders in another way, odd_node, find_behind and the asm
   for AVX-512 (TWO_NODES, BINDER_NODE, BINDER_KEY, LOOK and BEHIND) have to change with this. */
#if READER != SCALAR
/* `n` is the node but for the variables and flags that it has from its parts, which `from_part` are. */
INLINE void app_node(Out *o, Tables t, u64 before, u32 f, u32 a, __m256i n, __m256i from_part) {
    ExprNode *e = node_at(t, before) + 1, *p = node_at(t, f), *q = node_at(t, a);
    const __m256i x = _mm256_and_si256(from_part, _mm256_loadu_si256((void *)p)), y = _mm256_and_si256(from_part, _mm256_loadu_si256((void *)q));
    _mm256_storeu_si256((void *)e, _mm256_or_si256(_mm256_or_si256(n, x), y));
    finish_app(o, t, before, f, a);
}
#else
INLINE void app_node(Out *o, Tables t, u64 before, u32 f, u32 a) {
    ExprNode *e = node_at(t, before) + 1;
    e->a = f;
    e->b = a;
    e->d = (u32)before + ID_STEP;
    app_again(o, t, before);
}
#endif

#if READER == AVX512
/* The same for a binder. `below` are the variables and flags that it has from its body. */
__attribute__((unused)) INLINE void binder_node(Out *o, Tables t, u64 before, const int all, u32 type, u32 body, __m256i n, __m256i from_part, __m256i shifts, __m256i from_body) {
    ExprNode *e = node_at(t, before) + 1, *p = node_at(t, type), *q = node_at(t, body);
    __m256i below;
    n = _mm256_ternarylogic_epi32(n, from_part, _mm256_loadu_si256((void *)p), 0xf8);
    /* The variables of the body one down, so that ODD comes to the bit below, and its last two words as they are. */
    __asm__("vpmultishiftqb %2, %1, %0" : "=v"(below) : "v"(shifts), "m"(*(const __m256i_u *)q));
    _mm256_storeu_si256((void *)e, _mm256_ternarylogic_epi32(n, from_body, below, 0xf8));
    if (unlikely(next_has_top(t, before))) {
        /* The flags are those of the parts as well, which it adds in any case. */
        odd_node(o, (u32)before + ID_STEP, all ? FORALL : LAM, e->flags, e->a, type, body);
        return;
    }
    mark_part(t, type);
    mark_part(t, body);
    look_up(t, before, all ? KIND_ALL : KIND_LAM, type, body);
}
#endif

/* The same for a binder, of which the ids are in place. `word` has its kind and the binder info. */
INLINE void binder_from_ids(Out *o, Tables t, u64 before, const int all, u32 word, u32 name, u32 type, u32 body) {
    ExprNode *e = node_at(t, before) + 1, *p = node_at(t, type), *q = node_at(t, body);
    u64 r = q->info;
    /* A shift that keeps the sign of what has ODD. */
    e->info = p->info | (u64)((int64_t)r >> 1);
    e->d = (u32)before + ID_STEP;
    if (unlikely(next_is_odd(t, before))) {
        odd_node(o, (u32)before + ID_STEP, word >> 16 & 255, word >> 8 & 255, name, type, body);
        return;
    }
    set_word(e, ((word_of(p) | word_of(q)) & (HAS_FVAR | HAS_PARAM_UNIV) << 8) | word);
    mark_part(t, type);
    mark_part(t, body);
    look_up(t, before, all ? KIND_ALL : KIND_LAM, type, body);
}

/* ------------------------------------------------------------------ templates */

INLINE u64 least_of(u64 a, u64 b) { return a < b ? a : b; }
static u64 ten_to(u32 n) { u64 v = 1; while (n--) v *= 10; return v; }

static const char *const INFO[4] = {"default", "implicit", "strictImplicit", "instImplicit"}; /* BI_* */

/* Text with '0' for each digit. */
typedef struct { u32 n; char s[256]; } Text;
__attribute__((unused)) static void put(Text *t, const char *s) { u32 k = (u32)strlen(s); memcpy(t->s + t->n, s, k); t->n += k; }
__attribute__((unused)) static void digits(Text *t, u32 n) { memset(t->s + t->n, '0', n); t->n += n; }

#if READER != SCALAR
/* Which bytes are above '9', or which are below '0', of text whose byte i is known if `known` has bit i. */
static u64 mask_of(const Text *t, u32 size, const int below_zero, u64 *known) {
    u64 m = 0;
    *known = t->n >= size ? (size == 64 ? ~0ull : (1ull << size) - 1) : (1ull << t->n) - 1;
    for (u32 i = 0; i < size && i < t->n; i++) m |= (u64)(below_zero ? t->s[i] < '0' : t->s[i] > '9') << i;
    return m;
}

/* The bits of a mask of these that tell apart how long the numbers of a line are, for widths from 5 to 9.
   What comes after a line can be anything, so there is an entry for each value of the bits there.
   Those for app are of all of the line with AVX-512, and with AVX2 of the text after `{"app"`. */
#if READER == AVX512
#define APP_BITS 0x22a83a40000ull
#else
#define BN_BITS 0x3cd2520ull /* of `B,"name":N,"type":` */
#define APP_BITS (shapes_width == 9 ? 0xf0c35000ull : 0x78406a00ull)
/* Two quotation marks before A: with other text there an index could be between two entries. A reader has compared
   all up to A before it looks an application up. */
#define APP_ZEROS (shapes_width == 9 ? 0x44ull : 0x9ull)
#endif

/* Calls `fill` for each place that a line of this text has. False if one is taken. */
static int each_place(const Text *t, u32 size, u64 bits, const int below_zero, u8 *used, void (*fill)(u32, u32, u32), u32 a, u32 b) {
    u64 known, m = mask_of(t, size, below_zero, &known), free = bits & ~known;
    u64 more = 0;
    do {
        u32 at = (u32)_pext_u64((m & known) | more, bits);
        if (used[at >> 3] >> (at & 7) & 1) return 0;
        used[at >> 3] |= (u8)(1 << (at & 7));
        fill(at, a, b);
        more = (more - free) & free;
    } while (more);
    return 1;
}
#endif

static u32 shapes_width; /* what the templates are for, or 0 */
/* Nothing here is for more expressions than COPY_IDS, which has nine digits and begins with 2. That is only so in a line's own id: as a
   part no reader takes one from here on. With AVX-512 these ids have templates to themselves, for which `shapes_high` is 1. */
#define HIGH_IDS 200000000u
static u32 shapes_high;
static const char APP_TEXT[] = "{\"app\":{\"arg\":", FN_TEXT[] = ",\"fn\":", IE_TEXT[] = "},\"ie\":", END_TEXT[] = "}\n";
static const char NAME_TEXT[] = ",\"name\":", TYPE_TEXT[] = ",\"type\":";
#if READER == AVX512
static const char CONST_TEXT[] = "{\"const\":{\"name\":", US_TEXT[] = ",\"us\":[", US_END_TEXT[] = "]},\"ie\":";
#endif
static const char LAM_TEXT[] = "{\"ie\":", LAM_TEXT_2[] = ",\"lam\":{\"binderInfo\":\"", ALL_TEXT[] = "{\"forallE\":{\"binderInfo\":\"";

#if READER != SCALAR
static void fill_app(u32 at, u32 a, u32 f);

/* An entry for each application line, from byte `from` on. */
static int app_places(u32 width, u32 from, u32 size) {
    static u8 used[1 << 7];
    memset(used, 0, sizeof used);
    for (u32 a = 1; a <= width; a++)
        for (u32 f = 1; f <= width; f++) {
            Text t = {0};
            put(&t, APP_TEXT + from); digits(&t, a); put(&t, FN_TEXT); digits(&t, f);
            put(&t, IE_TEXT); digits(&t, width); put(&t, END_TEXT);
#if READER == AVX2
            if (width < 9) memmove(t.s + 4, t.s + 8, 12);
#endif
            if (!each_place(&t, size, APP_BITS, 0, used, fill_app, a, f)) return 0;
        }
    return 1;
}
#if READER == AVX2
static void fill_bn(u32 at, u32 b, u32 n);
/* And one for each beginning of `B,"name":N,"type":`. */
static int bn_places(u32 width, u32 size) {
    static u8 used[1 << 8];
    memset(used, 0, sizeof used);
    for (u32 b = 1; b <= width; b++)
        for (u32 n = 1; n <= MAX_NAME_DIGITS; n++) {
            Text t = {0};
            digits(&t, b); put(&t, NAME_TEXT); digits(&t, n); put(&t, TYPE_TEXT);
            if (!each_place(&t, size, BN_BITS, 0, used, fill_bn, b, n)) return 0;
        }
    return 1;
}
#endif
#endif

/* ------------------------------------------------------------------ the other lines */

/* These read text from `*p` on and move it behind. No number that they do not take is below 2^32 - 1
   or, of `number`, below 2^64 - 1. */
INLINE u64 load8(const void *p) { u64 x; memcpy(&x, p, 8); return x; }
INLINE u32 load4(const void *p) { u32 x; memcpy(&x, p, 4); return x; }
__attribute__((unused)) INLINE u32 load2(const void *p) { u16 x; memcpy(&x, p, 2); return x; }
/* Whether the `n` bytes that are known when compiling are at `p`. It may read 16. */
#if READER != SCALAR
INLINE int same_text(const u8 *p, const char *s, const u32 n) {
    char c[16] = {0}, m[16] = {0};
    for (u32 i = 0; i < n; i++) c[i] = s[i], m[i] = -1;
    if (n == 8) return load8(p) == load8(c);
    if (n < 4) return load4(p) << (32 - 8 * n) == load4(c) << (32 - 8 * n);
    if (n < 8) return load8(p) << (64 - 8 * n) == load8(c) << (64 - 8 * n);
    const __m128i want = _mm_set_epi64x((long long)load8(c + 8), (long long)load8(c)), care = _mm_set_epi64x((long long)load8(m + 8), (long long)load8(m));
    return _mm_testz_si128(_mm_xor_si128(_mm_loadu_si128((const void *)p), want), care);
}
#else
INLINE int same_text(const u8 *p, const char *s, u32 n) { return memcmp(p, s, n) == 0; }
#endif
#if READER == SCALAR
#define TEXT_IS(p, s) same_text(p, s, sizeof s - 1 + 0 * sizeof(char[sizeof s <= 17 ? 1 : -1]))
#else
INLINE int same_16(const u8 *p, const __m128i_u *want, const __m128i_u *care) {
    __m128i v = _mm_loadu_si128((const void *)p);
#if defined(PLAIN_C)
    return _mm_testz_si128(_mm_xor_si128(v, *want), *care);
#else
    int is;
    __asm__("vpxor %2, %1, %1\n\tvptest %3, %1" : "=@ccz"(is), "+x"(v) : "m"(*want), "m"(*care) : "cc");
    return is;
#endif
}
#define TEXT_IS(p, s) (sizeof s - 1 <= 8 ? same_text(p, s, sizeof s - 1) : __extension__({                                      \
    static const char want_[sizeof s <= 17 ? 17 : -1] __attribute__((aligned(16))) = s;                                         \
    static const u8 care_[16] __attribute__((aligned(16))) = {[0 ... sizeof s - 2] = 255};                                      \
    same_16(p, (const __m128i *)want_, (const __m128i *)care_); }))
#endif

#if READER == SCALAR
INLINE u64 digits_of(const u8 **p, u32 most) {
    const u8 *q = *p;
    u64 v = 0;
    while (*q >= '0' && *q <= '9' && q - *p < 16) v = v * 10 + (*q++ - '0');
    u64 n = (u64)(q - *p);
    if (n == 0 || n > most || (n > 1 && **p == '0')) v = ~0ull;
    *p = q;
    return v;
}
INLINE u64 number(const u8 **p) { return digits_of(p, 15); }
INLINE u32 small_number(const u8 **p) { return (u32)digits_of(p, 8); }
INLINE u32 plain_text(const u8 *p) {
    u32 n = 0;
    while (n < 32 && p[n] >= 32 && p[n] < 128 && p[n] != '"' && p[n] != '\\') n++;
    return n;
}
INLINE void put_short(Str *to, const u8 *p, u32 n) {
    memset(to, 0, sizeof *to);
    memcpy(to, p, n);
    to->text[23] = (u8)(n + 128);
}
#else
#define BAD 128
#define B4(x) x, x, x, x
static const u8 align_right[56] = {B4(BAD), B4(BAD), B4(BAD), B4(BAD), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                   B4(BAD), B4(BAD), B4(BAD), B4(BAD), B4(BAD), B4(BAD)};
/* The least number that has as many digits, or one that none is above. */
static const u32 least_small[33] = {1, 0, 10, 100, 1000, 10000, 100000, 1000000, 10000000, [9 ... 32] = ~0u};
static const u64 least[33] = {1, 0, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000, 10000000000, 100000000000,
                              1000000000000, 10000000000000, 100000000000000, [16 ... 32] = ~0ull};
#if defined(PLAIN_C)
#define WITH_MEMORY(to, intrinsic, op, x, c, type) to = intrinsic(x, *(const type *)(c))
#else
#define WITH_MEMORY(to, intrinsic, op, x, c, type) __asm__(op " %1, %2, %0" : "=x"(to) : "m"(*(const type *)(c)), "x"(x))
#endif
/* Its value digit by digit, and how many there are: 32 if it has more than 15. */
INLINE u32 digits_at(const u8 *p, __m128i *x) {
    /* These and those below have their constants in memory, as Clang would load all of them at each call of other_lines. */
    __m128i v = _mm_loadu_si128((const void *)p), over;
    static const u8 zeros[16] __attribute__((aligned(16))) = {[0 ... 15] = 208}, most[16] __attribute__((aligned(16))) = {[0 ... 15] = 118};
    WITH_MEMORY(v, _mm_add_epi8, "vpaddb", v, zeros, __m128i);
    WITH_MEMORY(over, _mm_adds_epu8, "vpaddusb", v, most, __m128i);
    *x = v;
    return (u32)_tzcnt_u32((u32)_mm_movemask_epi8(over));
}
/* These have their constants in memory. Clang would keep them in registers, of which there are
   too few, or load them before each of the few lines that need them. */
#if defined(PLAIN_C)
#define FROM_MEMORY(name, type, intrinsic, op) INLINE type name(type x, const type *c) { return intrinsic(x, *c); }
#else
#define FROM_MEMORY(name, type, intrinsic, op) INLINE type name(type x, const type *c) { __asm__(op " %1, %0, %0" : "+x"(x) : "m"(*c)); return x; }
#endif
FROM_MEMORY(maddubs_by, __m128i, _mm_maddubs_epi16, "vpmaddubsw")
FROM_MEMORY(madd_by, __m128i, _mm_madd_epi16, "vpmaddwd")
#undef FROM_MEMORY
static const struct { __m128i tens, hundreds, myriads; } BY = {{0x010a010a010a010a, 0x010a010a010a010a}, {1ll << 48 | 100ll << 32 | 1 << 16 | 100, 1ll << 48 | 100ll << 32 | 1 << 16 | 100},
                                                               {1ll << 48 | 10000ll << 32 | 1 << 16 | 10000, 1ll << 48 | 10000ll << 32 | 1 << 16 | 10000}};
INLINE __m128i eights(__m128i x) {
    x = madd_by(maddubs_by(x, &BY.tens), &BY.hundreds);
    return madd_by(_mm_packus_epi32(x, x), &BY.myriads);
}
INLINE u64 number(const u8 **p) {
    __m128i x;
    const u32 n = digits_at(*p, &x);
    const u64 y = (u64)_mm_cvtsi128_si64(eights(_mm_shuffle_epi8(x, _mm_loadu_si128((const void *)(align_right + n)))));
    const u64 v = (y >> 32) + (u64)(u32)y * 100000000;
    *p += n;
    return v < least[n] ? ~0ull : v;
}
INLINE u32 small_number(const u8 **p) {
    __m128i x;
    const u32 n = digits_at(*p, &x);
    /* Of 9 digits and more it is something, and too small. */
    const u32 v = (u32)_mm_cvtsi128_si32(eights(_mm_shuffle_epi8(x, _mm_loadl_epi64((const void *)(align_right + 8 + n)))));
    *p += n;
    return v < least_small[n] ? ~0u : v;
}
#undef BAD
#undef B4
/* How many of the next 32 bytes come before one that ends a string or is no plain character. */
INLINE u32 plain_text(const u8 *p) {
    static const u8 of[3][32] __attribute__((aligned(32))) = {{[0 ... 31] = '"'}, {[0 ... 31] = '\\'}, {[0 ... 31] = 31}};
    const __m256i v = _mm256_loadu_si256((const void *)p);
    __m256i a, b, c;
    WITH_MEMORY(a, _mm256_cmpeq_epi8, "vpcmpeqb", v, of[0], __m256i);
    WITH_MEMORY(b, _mm256_cmpeq_epi8, "vpcmpeqb", v, of[1], __m256i);
    WITH_MEMORY(c, _mm256_min_epi8, "vpminsb", v, of[2], __m256i); /* v where that is less, and so are those above 127 */
    c = _mm256_cmpeq_epi8(c, v);
    return (u32)_tzcnt_u32((u32)_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(a, b), c)));
}
static const u8 str_care[64] = {[0 ... 23] = 255};
INLINE void put_short(Str *to, const u8 *p, u32 n) {
    __m256i v = _mm256_and_si256(_mm256_loadu_si256((const void *)p), _mm256_loadu_si256((const void *)(str_care + 24 - n)));
    _mm_storeu_si128((void *)to, _mm256_castsi256_si128(v));
    const u64 rest = (u64)_mm_cvtsi128_si64(_mm256_extracti128_si256(v, 1)) | (u64)(n + 128) << 56;
    memcpy(to->text + 16, &rest, 8);
}
#endif

/* What the line of a constant gives, before `},"ie":I}`. */
typedef struct { u32 name, us, count, flags; } Const;
#define MAX_US 48

/* Reads that and returns where its `]` is, or 0. The universes are behind the end of `us` then, and
   the caller makes that longer if the rest of the line is right too. No line of 160 bytes is taken. */
INLINE const u8 *const_line(const Out *o, const u8 *p, Const *c) {
    if (!TEXT_IS(p, "{\"const\":{\"name\"") || p[16] != ':') return 0;
    const u8 *q = p + 17;
    c->name = small_number(&q);
    if (c->name - 1 >= (u32)o->names - 1 || !TEXT_IS(q, ",\"us\":[")) return 0; /* not 0 either */
    q += 7;
    const u64 from = o->us_len;
    if (o->us_cap - from < MAX_US) return 0;
    u32 *us = o->us + from, n = 0, params = 0;
    if (*q != ']') for (;; q++) {
        const u32 u = small_number(&q);
        if (u >= o->levels_known) return 0;
        us[n++] = u;
        params |= o->levels[u].has_param;
        if (*q == ']') break;
        if (*q != ',' || q > p + 100) return 0;
    }
    c->us = (u32)from;
    c->count = n;
    c->flags = params * HAS_PARAM_UNIV;
    return q;
}
/* Makes expression `before` + ID_STEP. */
INLINE void const_node(Out *o, Tables t, u64 before, const Const *c) {
    ExprNode *e = node_at(t, before) + 1;
    e->a = c->name;
    e->b = c->us;
    e->c = c->count;
    e->d = (u32)before + ID_STEP;
    set_word(e, WORD(CONST, c->flags));
    o->us_len = c->us + c->count;
}

#if READER == AVX512
/* All of the line of expression `before` + ID_STEP, for one that has no template. Returns the next line, or 0. */
SLOW const u8 *long_const(Out *o, const u8 *p, u64 before) {
    Const c;
    p = const_line(o, p, &c);
    if (!p || !TEXT_IS(p, "]},\"ie\":")) return 0;
    p += 8;
    if (number(&p) != before / ID_STEP + 1 || !TEXT_IS(p, "}\n")) return 0;
    const_node(o, o->t, before, &c);
    return p + 2;
}
#endif

/* Reads the line of a `let` that is expression `before` + ID_STEP, and makes that as index_other and
   index_expr of parser.blood do. Returns the next line, or 0. */
SLOW const u8 *let_line(Out *o, const u8 *p, u64 before) {
    const u32 id = (u32)before + ID_STEP, own = id / ID_STEP;
    if (!TEXT_IS(p, "{\"ie\":")) return 0;
    p += 6;
    if (number(&p) != own || !TEXT_IS(p, ",\"letE\":{\"body\":")) return 0;
    p += 16;
    const u64 body = number(&p);
    if (body >= own || !TEXT_IS(p, ",\"name\":")) return 0;
    p += 8;
    const u32 name = small_number(&p);
    if (name >= o->names || !TEXT_IS(p, ",\"nondep\":")) return 0;
    p += 10;
    const int nondep = *p == 't';
    if (nondep ? !TEXT_IS(p, "true,\"type\":") : !TEXT_IS(p, "false,\"type\":")) return 0;
    p += 13 - nondep;
    const u64 type = number(&p);
    if (type >= own || !TEXT_IS(p, ",\"value\":")) return 0;
    p += 9;
    const u64 value = number(&p);
    if (value >= own || !TEXT_IS(p, "}}\n")) return 0;

    const Tables t = o->t;
    const u32 parts[3] = {(u32)type * ID_STEP, (u32)value * ID_STEP, (u32)body * ID_STEP};
    ExprNode *e = node_at(t, id);
    u64 m = 0;
    u32 flags = 0, range = 0;
    for (int i = 0; i < 3; i++) {
        const ExprNode *x = node_at(t, parts[i]);
        u32 r = loaded_range(x);
        u64 v = x->info & (FV_ALL | MANY);
        if (i == 2) {
            r -= r != 0;
            v = under_binder(v);
        }
        if (r > range) range = r;
        flags |= x->flags;
        m |= v;
        mark_part(t, parts[i]);
    }
    if (range == 0) m = 0;
    else if (m & MANY) m = many_below(range);
    e->info = m | ODD;
    e->raw_range = range;
    e->a = name;
    e->b = parts[0];
    e->c = parts[1];
    e->d = parts[2];
    set_word(e, WORD(LET, (flags & (HAS_FVAR | HAS_PARAM_UNIV)) | (nondep ? NONDEP : 0)));
    o->odd[o->odd_count++] = own;
    return p + 3;
}

/* The same for a projection: its copies are found by the first expression like its structure, and by the name of
   the type and the number of the field together. */
SLOW const u8 *proj_line(Out *o, const u8 *p, u64 before) {
    const u32 id = (u32)before + ID_STEP, own = id / ID_STEP;
    if (!TEXT_IS(p, "{\"ie\":")) return 0;
    p += 6;
    if (number(&p) != own || !TEXT_IS(p, ",\"proj\":{\"idx\":")) return 0;
    p += 15;
    const u64 field = number(&p);
    if (field >> 32 || !TEXT_IS(p, ",\"struct\":")) return 0;
    p += 10;
    const u64 from = number(&p);
    if (from >= own || !TEXT_IS(p, ",\"typeName\":")) return 0;
    p += 12;
    const u32 name = small_number(&p);
    if (name == 0 || name >= o->names || !TEXT_IS(p, "}}\n")) return 0;

    const Tables t = o->t;
    const u32 part = (u32)from * ID_STEP, range = loaded_range(node_at(t, part));
    const ExprNode *x = node_at(t, part);
    ExprNode *e = node_at(t, id);
    u64 m = x->info & (FV_ALL | MANY);
    u32 first = id;
    mark_part(t, part);
    if (range == 0) m = 0;
    else if (m & MANY) {
        m = ODD | many_below(range);
        o->odd[o->odd_count++] = own;
    } else if (m) {
        const u64 key = copy_key((x->tag == LET ? part : x->d) ^ KIND_PROJ, 0), which = (u64)name << 32 | field;
        const u32 more = name * 64 + (u32)field;
        for (u64 at = first_place(t, key + (u64)more * 4);; at = next_place(t, at)) {
            Copy *c = copy_at(t, at);
            if (c->id == 0) {
                linked++;
                c->left = 0;
                c->right = which;
                c->key = key;
                c->id = id;
                c->more = more;
                break;
            }
            if (c->key == key && c->right == which) { first = c->id; break; }
        }
    }
    e->info = m;
    e->raw_range = range;
    e->a = name;
    e->b = (u32)field;
    e->c = part;
    e->d = first;
    set_word(e, WORD(PROJ, x->flags & (HAS_FVAR | HAS_PARAM_UNIV)));
    return p + 3;
}

#if READER != AVX2
INLINE int text_is(const u8 **p, const char *s) {
    const u64 n = strlen(s);
    if (memcmp(*p, s, n)) return 0;
    *p += n;
    return 1;
}
/* A number below `most` that a line has as a part. */
INLINE int part(const u8 **p, u64 most, u32 *x) {
    const u64 v = number(p);
    *x = (u32)v;
    return v < most && v < HIGH_IDS;
}
/* Reads the line of a binder that is expression `before` + ID_STEP, and makes that. With AVX-512 this is for the few that have no template. */
SLOW const u8 *binder_line(Out *o, const u8 *p, u64 before) {
    const Tables t = o->t;
    const u64 own = before / ID_STEP + 1;
    const int all = p[2] == 'f';
    u32 a, b, name, info = 0;
    if (!text_is(&p, all ? ALL_TEXT : LAM_TEXT) || (!all && (number(&p) != own || !text_is(&p, LAM_TEXT_2)))) return 0;
    while (info < 4 && !text_is(&p, INFO[info])) info++;
    if (info == 4 || !text_is(&p, "\",\"body\":") || !part(&p, own, &b) || !text_is(&p, NAME_TEXT)
        || !part(&p, least_of(o->names, ten_to(MAX_NAME_DIGITS)), &name) || !text_is(&p, TYPE_TEXT) || !part(&p, own, &a)) return 0;
    if (all ? !text_is(&p, IE_TEXT) || number(&p) != own || !text_is(&p, END_TEXT) : !text_is(&p, "}}\n")) return 0;
    ExprNode *e = node_at(t, before) + 1;
    e->a = name;
    e->b = a * ID_STEP;
    e->c = b * ID_STEP;
    binder_from_ids(o, t, before, all, WORD(all ? FORALL : LAM, info), name, a * ID_STEP, b * ID_STEP);
    return p;
}
#endif

/* name_mix, str_name_hash and num_name_hash of parser.blood. */
INLINE u64 name_mix(u64 h, u64 x) { h = (h ^ x) * 0x9e3779b97f4a7c15ull; return h ^ h >> 32; }
INLINE u32 str_name_hash(u32 pre, const u8 *s, u32 n) {
    u64 h = name_mix(pre, n);
    if (n >= 8) {
        for (u32 i = 0; i < n - 8; i += 8) h = name_mix(h, load8(s + i));
        h = name_mix(h, load8(s + n - 8));
    } else if (n >= 4) h = name_mix(h, (u64)load4(s) << 32 | load4(s + n - 4));
    else if (n) h = name_mix(h, (u64)s[0] << 16 | (u64)s[n / 2] << 8 | s[n - 1]);
    return (u32)h;
}
INLINE u32 num_name_hash(u32 pre, u64 num) { return (u32)name_mix(name_mix(pre, 0x517cc1b727220a95ull), num); }

#if READER != AVX512 /* which has the own id of a name as a number */
/* No line fits this: it would need a 0 where the text after the id has its comma. */
#define NO_NAME (NextName){.id = ~0ull, .care = 255}
/* Writes the digits of `due` where they are read from. */
INLINE void put_due(Out *o) {
    memcpy(o->due_text, "{\"in\":", 6);
    memset(o->due_care, 255, 6);
    memcpy(o->due_text + 6, &o->due.digits, 8);
    memcpy(o->due_care + 6, &o->due.care, 8);
}
/* NextName.step of parser.blood where it has to carry. */
KEEPS void carry(Out *o, u64 digits) {
    for (u64 one = o->due.one;;) {
        if (one == 1) { o->due.width = digits = 0; break; } /* a 0 for each digit fits no line */
        digits = digits - 10 * one + (one >> 8);
        one >>= 8;
        if ((digits & one * 255) != one * 58) break;
    }
    memcpy(o->due_text + 6, &digits, 8);
}
INLINE void next_name(Out *o) {
    const u64 digits = load8(o->due_text + 6) + o->due.one;
    if (unlikely(digits >= o->due.end)) carry(o, digits);
    else memcpy(o->due_text + 6, &digits, 8);
}
#endif

/* How long the text of a name is that plain_text does not have all of, up to the `"` after it. 0 if it is no UTF-8 as
   src/parser.blood wants it, has an escape or a control character, or is too long: a line may have 11 * TEXT_READ bytes. */
#define MOST_TEXT 1000
SLOW u32 long_text(const u8 *p) {
    u32 n = 0;
    for (;;) {
        const u32 plain = plain_text(p + n);
        n += plain;
        if (n >= MOST_TEXT) return 0;
        if (plain == 32) continue;
        const u32 c = p[n], d = p[n + 1];
        if (c == '"') return n;
        /* The first byte says how many follow, and the second one is limited further after some. */
        const u32 more = c < 0xc2 ? 0 : c < 0xe0 ? 1 : c < 0xf0 ? 2 : c < 0xf5 ? 3 : 0;
        if (!more || d < (c == 0xe0 ? 0xa0 : c == 0xf0 ? 0x90 : 0x80) || d > (c == 0xed ? 0x9f : c == 0xf4 ? 0x8f : 0xbf)) return 0;
        for (u32 i = 2; i <= more; i++) if (p[n + i] >> 6 != 2) return 0;
        n += more + 1;
    }
}

/* Gives the name that is due these parts, unless there may be one with them by its hash, or the tables are full. */
INLINE int add_name(Out *o, u32 pre, u32 last, u32 hash) {
    const u64 id = o->names;
    if (id >= o->names_full) return 0;
    u64 at = hash & o->mask;
    for (; o->slots[at]; at = (at + 1) & o->mask) if (o->slots[at] >> 32 == hash) return 0;
    o->slots[at] = (u64)hash << 32 | id;
    o->name_at[id] = (Name){pre, last};
    o->names = id + 1;
#if READER != AVX512
    next_name(o);
#endif
    return 1;
}

/* Whether register_known_name of env.blood may want this name. */
INLINE int may_be_known(const Out *o, u32 pre, u32 n) { return pre <= o->roots && n >= 2 && n <= 10 && (pre || !o->all_roots); }

/* Adds a number that does not fit in the name itself. */
INLINE int add_big(Out *o, u32 pre, u64 num, u32 hash) {
    Vec *const nums = o->nums;
    const u64 n = nums->len;
    if (n >= nums->cap || n >= 1u << 30 || !add_name(o, pre, (u32)n * 4, hash)) return 0;
    ((u64 *)nums->at)[n] = num;
    nums->len = n + 1;
    return 1;
}

#if READER == AVX512
#define NAME_LINE_IS SLOW
#else
#define NAME_LINE_IS INLINE
#endif
/* Reads the line of a name. Returns the next line, or 0. */
NAME_LINE_IS const u8 *name_line(Out *o, const u8 *p) {
#if READER == AVX512
    if (!TEXT_IS(p, "{\"in\":")) return 0;
    p += 6;
    if (small_number(&p) != o->names) return 0;
#else
    if (!TEXT_IS(p, "{\"in\":") || (load8(p + 6) ^ load8(o->due_text + 6)) & o->due.care) return 0;
    p += 6 + o->due.width;
#endif
    if (p[2] == 'n') {
        if (!TEXT_IS(p, ",\"num\":{\"i\":")) return 0;
        p += 12;
        const u64 num = number(&p);
        if (num == ~0ull || !TEXT_IS(p, ",\"pre\":")) return 0;
        p += 7;
        const u32 pre = small_number(&p), hash = num_name_hash(pre, num);
        if (pre >= o->names || !TEXT_IS(p, "}}\n")) return 0;
        if (likely(num < NAME_SMALL)) return add_name(o, pre, (u32)num << 2 | 2, hash) ? p + 3 : 0;
        return add_big(o, pre, num, hash) ? p + 3 : 0;
    }
    if (!TEXT_IS(p, ",\"str\":{\"pre\":")) return 0;
    p += 14;
    const u32 pre = small_number(&p);
    if (pre >= o->names || !TEXT_IS(p, ",\"str\":\"")) return 0;
    p += 8;
    u32 n = plain_text(p);
    const u32 at = o->strs_len;
    if (unlikely(n >= SHORT_STR || !TEXT_IS(p + n, "\"}}\n"))) {
        n = long_text(p);
        if (n == 0 || (n >= SHORT_STR && o->longs_len - o->longs_count < 4) || !TEXT_IS(p + n, "\"}}\n")) return 0;
    }
    if (may_be_known(o, pre, n)) return 0;
    if (!add_name(o, pre, at << 1 | 1, str_name_hash(pre, p, n))) return 0;
    o->strs_len = at + 1;
    if (likely(n < SHORT_STR)) put_short(o->str_at + at, p, n);
    else { /* fast_run of parser.blood puts the text in place of an empty one */
        const u64 from = (u64)(p - o->text);
        const u32 l[4] = {at, n, (u32)from, (u32)(from >> 32)};
        o->str_at[at] = (Str){.text = {[SHORT_STR - 1] = 128}};
        memcpy(o->longs + o->longs_count, l, sizeof l);
        o->longs_count += 4;
    }
    return p + n + 4;
}

/* The line of a theorem or a definition, with `exprs` expressions before it. Returns the next line, or 0. */
INLINE const u8 *decl_line(Out *o, const u8 *p, u32 exprs, const int def) {
    const u32 names = (u32)o->names;
    Decl d = {.kind = def ? DEF : THM, .aux_idx = NONE, .hint_kind = HINT_OPAQUE};
    if (def ? !TEXT_IS(p, "{\"def\":{\"all\":[") : !TEXT_IS(p, "{\"thm\":{\"all\":[")) return 0;
    p += 15;
    d.name = small_number(&p);
    if (d.name - 1 >= names - 1 || *p++ != ']') return 0;
    if (def) {
        if (!TEXT_IS(p, ",\"hints\":")) return 0;
        p += 9;
        if (p[1] == '"') {
            if (!TEXT_IS(p, "{\"regular\":")) return 0;
            p += 11;
            d.hint_kind = HINT_REGULAR;
            d.hint_height = small_number(&p);
            if (d.hint_height == ~0u || *p++ != '}') return 0;
        } else {
            if (p[1] == 'a') d.hint_kind = HINT_ABBREV;
            if (p[1] == 'a' ? !TEXT_IS(p, "\"abbrev\"") : !TEXT_IS(p, "\"opaque\"")) return 0;
            p += 8;
        }
    }
    if (!TEXT_IS(p, ",\"levelParams\":[")) return 0;
    p += 16;
    const u64 from = o->lparams->len, full = o->lparams->cap;
    u32 *const lparams = o->lparams->at;
    u64 to = from;
    if (from >= 1u << 30) return 0;
    if (*p == ']') p++;
    else for (const u8 *const last = p + 300;;) {
        const u32 u = small_number(&p);
        if (u - 1 >= names - 1 || to == full || p > last) return 0;
        lparams[to++] = u;
        const u8 c = *p++;
        if (c == ']') break;
        if (c != ',') return 0;
    }
    if (!TEXT_IS(p, ",\"name\":")) return 0;
    p += 8;
    if (small_number(&p) != d.name) return 0;
    if (def) {
        if (!TEXT_IS(p, ",\"safety\":\"safe\"")) return 0;
        p += 16;
    }
    if (!TEXT_IS(p, ",\"type\":")) return 0;
    p += 8;
    const u64 type = number(&p);
    if (type >= exprs || !TEXT_IS(p, ",\"value\":")) return 0;
    p += 9;
    const u64 value = number(&p);
    if (value >= exprs || !TEXT_IS(p, "}}\n")) return 0;
    d.type_expr = (u32)type;
    d.value_expr = (u32)value;
    /* add_decl keeps `by_name` as long as the names are. */
    u32 *known = (u32 *)o->by_name->at + d.name;
    if (o->by_name->len < names || *known != NONE || o->decls_len >= o->decls_full) return 0;
    d.lparams_off = (u32)from;
    d.lparams_len = (u32)(to - from);
    d.block_order = o->block_order++;
    o->lparams->len = to;
    o->decl_names[o->names_len++] = d.name;
    *known = o->decls_len;
    o->decls[o->decls_len++] = d;
    return p + 3;
}

#if READER != SCALAR
/* `p` and `by` bytes more, right from memory. */
__attribute__((unused)) INLINE const u8 *moved(const u8 *p, const u64 *by) {
#if defined(PLAIN_C)
    return p + *by;
#else
    __asm__("addq %1, %0" : "+r"(p) : "m"(*by) : "cc");
    return p;
#endif
}
#endif

/* Reads a line that makes no expression. Returns the next one, or 0. */
INLINE const u8 *other_line(Out *o, const u8 *p, u64 before) {
    if (p[2] == 'i') return name_line(o, p);
    if (p[2] == 't') return decl_line(o, p, (u32)(before / ID_STEP) + 1, 0);
    if (p[2] == 'd') return decl_line(o, p, (u32)(before / ID_STEP) + 1, 1);
    return 0;
}
#if READER != AVX512 /* which has them where the others are */
/* Reads such lines up to one that is something else or begins behind `most`. */
SLOW const u8 *other_lines(Out *o, const u8 *p, const u8 *most, u64 before) {
    while (p <= most) {
        const u8 *q = other_line(o, p, before);
        if (!q) break;
        p = q;
    }
    return p;
}
#endif

/* Says that `id` is the next one, which is before `full`, or the one after that. */
INLINE void count_from(Out *o, NextLine *st, u64 id) {
    o->before = (id - 1) * ID_STEP;
    o->stop = (id - id % 10 + 9) * ID_STEP;
    o->hundred = (id - id % 100 + 99) * ID_STEP;
    for (u32 i = 0; i < shapes_width; i++, id /= 10) st->tail[15 - i] = (u8)('0' + id % 10);
}

/* Has more expressions after o->full read, up to the next multiple of 1000. Returns 0 if there is no place for them. */
__attribute__((unused)) INLINE int more_lines(Out *o) {
    const u64 id = o->full / ID_STEP + 1;
    if (id >= o->limit || o->odd_len - o->odd_count < 1000) return 0;
    o->full = (least_of(id - id % 1000 + 1000, o->limit) - 1) * ID_STEP;
    return 1;
}

#if READER == AVX2
/* After the last line of ten: counts on, and goes out if the text to read or what `tail` can count ends here.
   COUNT_ID adds to the digits of the line's own id, wherever a reader has them. */
#define NEXT_TEN                                                                                                                \
    if (unlikely(before == hundred)) {                                                                                          \
        if (before == o->full) goto out; /* that is the end of a hundred */                                                     \
        hundred += 100 * ID_STEP;                                                                                               \
        COUNT_ID(K.hundred);                                                                                                    \
    }                                                                                                                           \
    stop += 10 * ID_STEP;                                                                                                       \
    COUNT_ID(K.ten);                                                                                                            \
    if (unlikely(p > most)) goto out;
#endif

/* ------------------------------------------------------------------ reading with AVX-512 */
#if READER == AVX512

/* VPERMI2B brings each byte of a line to a place that depends only on what it is, with constants where a line has none.
   Then all of the text is right if, after one subtraction, no byte is above its span. The last 8 digits of each number have a group
   of 8 bytes to themselves, and three multiplications make of each group its number, in the upper half of a word of 64 bits.
   The groups are

     0  A or T       1  A of a second application
     2  F or B       3  F of a second one
     4  the own id   5  that of a second one
     6  N            7  1 for the line in its last byte

   The bytes of the groups that a line has no number for take its text, which is 0 once it is right, and, where that does not matter,
   the first digit of each number of several, which must not be 0. A ninth digit is text as well, always a 1, and its value is added.

   So the own id is a number like the others, and one vector, `due`, says for each group what it may be at most: the last id
   before the line, the line's own, the last name, and how many lines may be read before something has to be looked at. Counting a
   line is one addition to that, for all kinds of lines and whatever digits change. */
enum { ARG = 0, FN = 2, OWN = 4, NAME = 6, LEFT = 7, FIRST_ARG = 15, FIRST_FN = 31, FIRST_NAME = 47 };
/* What is free for text, and with that for ninth digits. All but the first 28 are only so for an application. */
static const u8 TEXT_AT[] = {8, 9, 10, 11, 12, 13, 14, 24, 25, 26, 27, 28, 29, 30, 40, 41, 42, 43, 44, 45, 46, 56, 57, 58, 59, 60, 61, 62, 48, 49, 50, 51};
enum { LOW_ZERO, LOW_DIGIT, LOW_ONE, LOW_NAMES, LOW_COMMA = LOW_NAMES + 2 }; /* places of K.low, which has NAME_CHARS from LOW_NAMES on. The text begins at 64 */
#define NAME_CHARS "\":,\"num\":{\"i\":,\"pre\":}}\n" "strstr\"" /* the text of a `num` line, and what a `str` line has more */

/* The sizes are 32 times 8: an index has 5 zeros below it, from ZERO_BITS, and is scaled by 8. */
typedef struct { __m512i pick, nine, second_nine; u64 next, unused[7]; } AppShape;
typedef struct { __m512i pick, text, nine; u64 care, next; u32 word, zero, unused[10]; } HeadShape; /* `word` is the last one of the node */
typedef struct { __m512i pick, nine; u64 next, unused[15]; } RestShape;
_Static_assert(sizeof(AppShape) == 256 && sizeof(HeadShape) == 256 && sizeof(RestShape) == 256, "templates");
#define ZERO_BITS 0x1full
enum { APP_NEXT = 192, HEAD_TEXT = 64, HEAD_CARE = 192, HEAD_NEXT = 200, REST_NEXT = 128 }; /* where these have what the asm reads */
_Static_assert(__builtin_offsetof(AppShape, next) == APP_NEXT && __builtin_offsetof(HeadShape, text) == HEAD_TEXT && __builtin_offsetof(HeadShape, care) == HEAD_CARE &&
               __builtin_offsetof(HeadShape, next) == HEAD_NEXT && __builtin_offsetof(HeadShape, word) == 208 && __builtin_offsetof(RestShape, next) == REST_NEXT, "templates");
/* As APP_BITS, for the beginning of a binder up to B, from byte 4 on, with ids of 5 digits, and for the rest of it. The former are
   of the bytes below '0', or 9 digits of B would hide their end. Those for a `lam` have the beginning of the next line in them. */
#define HEAD_BITS(all, width) ((all) ? 0xda50140000000ull : 0x6d2904000000000ull << ((width) - 5))
#define REST_BITS(all) ((all) ? 0xf814a000ull : 0x456294800ull)

static AppShape app_shape[1 << 10];
static HeadShape head_shape[2][1 << 9];
static RestShape rest_shape[2][1 << 10];
static struct {
    __m512i low, app_text, app_span, app_bound, bind_text[2], bind_span, bind_places;
    __m512i both, new_places, used_places, app_words; /* see APP_PAIRS */
    __m512i more_due, one_line, two_lines, tens, hundreds, myriads;
    __m512i const_text, const_span, const_bound, const_hundreds, const_myriads, const_nine;
    __m512i name_text, name_span, name_bound, name_tens, name_hundreds, name_myriads, one_name;
    u64 app_bits, head_bits[2], rest_bits[2], name_bits;
} K;

typedef struct { u8 pick[64], text[64]; u32 texts; const u8 *text_at; } Layout;
static void blank_layout(Layout *l) {
    *l = (Layout){.text_at = TEXT_AT};
    for (u32 g = 0; g <= NAME; g += 2) memset(l->pick + 8 * g, LOW_DIGIT, 8), memset(l->text + 8 * g, '0', 8);
    static const u8 firsts[] = {FIRST_ARG, FIRST_FN, FIRST_NAME};
    for (u32 i = 0; i < 3; i++) l->pick[firsts[i]] = LOW_ONE, l->text[firsts[i]] = '1';
    l->pick[8 * LEFT + 7] = LOW_ONE, l->text[8 * LEFT + 7] = '0';
}
static u32 lay_text(Layout *l, u32 from, const char *s) {
    for (; *s; s++, l->texts++) {
        l->text[l->text_at[l->texts]] = (u8)*s;
        l->pick[l->text_at[l->texts]] = (u8)(64 + from++);
    }
    return from;
}
/* A number of n digits from byte `from` on. */
static u32 lay_digits(Layout *l, u32 group, u32 from, u32 n) {
    for (u32 i = 0; i < n && i < 8; i++) l->pick[8 * group + 7 - i] = (u8)(64 + from + n - 1 - i);
    if (n > 1 && group != OWN) l->pick[8 * group + 15 - 16 * (group == NAME)] = (u8)(64 + from);
    return from + n;
}
/* What its ninth digit has to be, if it has one. */
static void lay_ninth(Layout *l, u32 from, u32 n, char is) {
    l->text[l->text_at[l->texts]] = (u8)(n == 9 ? is : '1');
    l->pick[l->text_at[l->texts++]] = n == 9 ? (u8)(64 + from) : LOW_ONE;
}
static __m512i nines_of(int a, int f, int own, u32 second) {
    u32 v[16] = {0};
    if (a) v[2 * (ARG + second) + 1] = 100000000u * ID_STEP;
    if (f) v[2 * (FN + second) + 1] = 100000000u * ID_STEP;
    if (own) v[2 * (OWN + second) + 1] = (shapes_high ? 2 : 1) * 100000000u * ID_STEP;
    return _mm512_loadu_si512(v);
}

static void app_layout(Layout *l, u32 a, u32 f) {
    const u32 width = shapes_width;
    blank_layout(l);
    memset(l->text + 8 * NAME, 0, 8), memset(l->pick + 8 * NAME, LOW_ZERO, 8);
    l->pick[FIRST_NAME] = LOW_ZERO, l->text[FIRST_NAME] = 0;
    u32 at = lay_text(l, 0, APP_TEXT);
    lay_ninth(l, at, a, '1');
    at = lay_text(l, lay_digits(l, ARG, at, a), FN_TEXT);
    lay_ninth(l, at, f, '1');
    at = lay_text(l, lay_digits(l, FN, at, f), IE_TEXT);
    lay_ninth(l, at, width, shapes_high ? '2' : '1');
    lay_text(l, lay_digits(l, OWN, at, width), END_TEXT);
}
static void fill_app(u32 at, u32 a, u32 f) {
    Layout l;
    app_layout(&l, a, f);
    app_shape[at] = (AppShape){.pick = _mm512_loadu_si512(l.pick), .nine = nines_of(a == 9, f == 9, shapes_width == 9, 0),
                               .second_nine = nines_of(a == 9, f == 9, shapes_width == 9, 1), .next = 29 + a + f + shapes_width};
}

/* A binder: first all up to B, then the rest, for which `pick` keeps what the former has given. */
static void bind_layout(Layout *head, Layout *rest, const int all, u32 body_at, u32 b, u32 n, u32 m) {
    const u32 width = shapes_width;
    const char ninth = shapes_high ? '2' : '1';
    blank_layout(head);
    lay_digits(head, FN, body_at, b);
    lay_ninth(head, body_at, b, '1');
    if (!all) {
        lay_digits(head, OWN, 2, width);
        lay_ninth(head, 2, width, ninth);
    }
    blank_layout(rest);
    for (u32 i = 0; i < 64; i++) rest->pick[i] = (u8)i;
    rest->texts = head->texts;
    memcpy(rest->text, head->text, 64);
    const u32 name_at = lay_text(rest, 0, NAME_TEXT), type_at = lay_text(rest, lay_digits(rest, NAME, name_at, n), TYPE_TEXT);
    lay_ninth(rest, type_at, m, '1');
    if (m < 9) rest->pick[TEXT_AT[rest->texts - 1]] = FIRST_ARG; /* there `head` has a '1' */
    u32 at = lay_digits(rest, ARG, type_at, m);
    if (all) {
        at = lay_text(rest, at, IE_TEXT);
        lay_ninth(rest, at, width, ninth);
        if (width < 9) rest->pick[TEXT_AT[rest->texts - 1]] = FIRST_ARG;
        lay_text(rest, lay_digits(rest, OWN, at, width), END_TEXT);
    } else lay_text(rest, at, "}}\n");
}
static u32 shapes_all; /* whether those are for a forallE, for these two */
static u32 head_text(Text *t, u32 info) {
    *t = (Text){0};
    if (shapes_all) put(t, ALL_TEXT + 4);
    else { put(t, LAM_TEXT + 4); digits(t, shapes_width); put(t, LAM_TEXT_2); }
    put(t, INFO[info]);
    put(t, "\",\"body\":");
    return t->n;
}
static void fill_head(u32 at, u32 info, u32 b) {
    Text t;
    Layout l, rest;
    const u32 n = head_text(&t, info);
    bind_layout(&l, &rest, (int)shapes_all, n, b, 1, 1);
    head_shape[shapes_all][at] = (HeadShape){
        .pick = _mm512_loadu_si512(l.pick), .text = _mm512_loadu_si512(t.s), .nine = nines_of(0, b == 9, !shapes_all && shapes_width == 9, 0),
        .care = ((1ull << n) - 1) & ~(shapes_all ? 0 : ((1ull << shapes_width) - 1) << 2), .next = 4 + n + b, .word = WORD(shapes_all ? FORALL : LAM, info)};
}
static void fill_rest(u32 at, u32 n, u32 m) {
    Layout head, l;
    bind_layout(&head, &l, (int)shapes_all, 40, 1, n, m);
    rest_shape[shapes_all][at] = (RestShape){.pick = _mm512_loadu_si512(l.pick), .nine = nines_of(m == 9, 0, shapes_all && shapes_width == 9, 0),
                                             .next = 16 + n + m + (shapes_all ? 9 + shapes_width : 3)};
}
/* An entry for each of these. Not for strictImplicit, which is rare and too long. */
static int bind_shapes(void) {
    static u8 used[1 << 7];
    memset(used, 0, sizeof used);
    for (u32 info = 0; info < 4; info++)
        for (u32 b = 1; info != 2 && b <= shapes_width; b++) {
            Text t;
            head_text(&t, info);
            digits(&t, b); put(&t, NAME_TEXT); digits(&t, 1);
            if (!each_place(&t, 64, HEAD_BITS(shapes_all, shapes_width), 1, used, fill_head, info, b)) return 0;
        }
    memset(used, 0, sizeof used);
    for (u32 n = 1; n <= MAX_NAME_DIGITS; n++)
        for (u32 m = 1; m <= shapes_width; m++) {
            Text t = {0};
            put(&t, NAME_TEXT); digits(&t, n); put(&t, TYPE_TEXT); digits(&t, m);
            if (shapes_all) { put(&t, IE_TEXT); digits(&t, shapes_width); } else put(&t, "}}\n{\"xx");
            if (!each_place(&t, 64, REST_BITS(shapes_all), 0, used, fill_rest, n, m)) return 0;
        }
    return 1;
}

/* Of each group its number is the upper half, dword 2 * group + 1. */
#define DWORD(group) (2 * (group) + 1)
#define UPPER 0xaaaa /* all of these */
#define OWN_NAME 14 /* a lower one, where `due` has the id of the next name */
static __m512i dwords_of(const u32 *at, const u32 *is, u32 n, u32 others) {
    u32 v[16];
    for (u32 i = 0; i < 16; i++) v[i] = others;
    for (u32 i = 0; i < n; i++) v[at[i]] = is[i];
    return _mm512_loadu_si512(v);
}
#define DWORDS(others, places, ...) dwords_of((const u32[])places, (const u32[])__VA_ARGS__, sizeof (const u32[])places / 4, others)
#define P(...) {__VA_ARGS__}

/* A constant with up to three universes, that have up to four digits each: they have a word each from byte 0 on, and then come their
   first digits. N is where it is for a binder, and always gives its first digit, as no constant has name 0. All up to N, from byte 8 of
   the line on, goes by how many digits N has, and the rest by CONST_BITS, which are of its bytes below '0'. */
enum { FIRST_US = 12, NINTH = 59, COMMAS = 60, CONST_NEXT = 62, CONST_COUNT }; /* at the latter two an entry has how long the rest is, and how many universes */
#define MOST_US 3
#define CONST_BITS (0xf2feull << 7)
static const u8 CONST_TEXT_AT[] = {15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 40, 41, 42, 43, 44, 45, 46, 56, 57, 58};
static __m512i const_name[65], const_shape[1 << 12];
static void const_layout(Layout *name, Layout *rest, u32 n, const u32 us[MOST_US]) {
    blank_layout(name);
    memset(name->pick, LOW_ZERO, 32), memset(name->text, 0, 32);
    memset(name->pick, LOW_DIGIT, 4 * MOST_US), memset(name->text, '0', 4 * MOST_US);
    memset(name->pick + FIRST_US, LOW_ONE, MOST_US), memset(name->text + FIRST_US, '1', MOST_US);
    memset(name->pick + COMMAS, LOW_COMMA, MOST_US - 1), memset(name->text + COMMAS, ',', MOST_US - 1);
    name->pick[NINTH] = LOW_ONE, name->text[NINTH] = '1';
    name->text_at = CONST_TEXT_AT;
    const u32 name_at = lay_text(name, 0, CONST_TEXT + 8);
    lay_digits(name, NAME, name_at, n);
    name->pick[FIRST_NAME] = (u8)(64 + name_at);
    *rest = *name;
    for (u32 i = 0; i < 64; i++) rest->pick[i] = (u8)i;
    u32 at = lay_text(rest, 0, US_TEXT), count = 0;
    for (; count < MOST_US && us[count]; count++) {
        const u32 d = us[count];
        if (count) rest->pick[COMMAS + count - 1] = (u8)(64 + at++);
        if (d > 1) rest->pick[FIRST_US + count] = (u8)(64 + at);
        for (u32 i = 0; i < d; i++) rest->pick[4 * count + 3 - i] = (u8)(64 + at + d - 1 - i);
        at += d;
    }
    at = lay_text(rest, at, US_END_TEXT);
    if (shapes_width == 9) rest->pick[NINTH] = (u8)(64 + at), rest->text[NINTH] = shapes_high ? '2' : '1';
    at = lay_text(rest, lay_digits(rest, OWN, at, shapes_width), END_TEXT);
    rest->pick[CONST_NEXT] = (u8)at;
    rest->pick[CONST_COUNT] = (u8)count;
}
static void fill_const(u32 at, u32 digits_of_two, u32 last) {
    Layout name, rest;
    const_layout(&name, &rest, 1, (const u32[]){digits_of_two / 8, digits_of_two % 8, last});
    const_shape[at] = _mm512_loadu_si512(rest.pick);
}
static int const_shapes(void) {
    static u8 used[1 << 9];
    Layout name, rest;
    memset(used, 0, sizeof used);
    memset(const_shape, 0, sizeof const_shape);
    for (u32 n = 1; n <= MAX_NAME_DIGITS; n++) {
        const_layout(&name, &rest, n, (const u32[]){0, 0, 0});
        const_name[n] = _mm512_loadu_si512(name.pick);
    }
    for (u32 i = 0; i < 5 * 5 * 5; i++) {
        const u32 us[] = {i / 25, i / 5 % 5, i % 5};
        if ((us[1] && !us[0]) || (us[2] && !us[1])) continue;
        Text t = {0};
        put(&t, US_TEXT);
        for (u32 k = 0; k < 3 && us[k]; k++) { if (k) put(&t, ","); digits(&t, us[k]); }
        put(&t, US_END_TEXT); digits(&t, shapes_width); put(&t, END_TEXT);
        if (!each_place(&t, 64, CONST_BITS, 1, used, fill_const, 8 * us[0] + us[1], us[2])) return 0;
    }
    K.const_text = _mm512_loadu_si512(rest.text);
    return 1;
}

static void prepare_text(void);
static int prepare(u32 width, u32 high) {
    shapes_width = width;
    shapes_high = high;
    Layout l, rest;
    u8 span[64] = {0}, low[64] = {[LOW_DIGIT] = '0', [LOW_ONE] = '1'};
    memcpy(low + LOW_NAMES, NAME_CHARS, sizeof NAME_CHARS);
    K.low = _mm512_loadu_si512(low);
    app_layout(&l, 1, 1);
    K.app_text = _mm512_loadu_si512(l.text);
    for (u32 g = 0; g <= OWN; g += 2) memset(span + 8 * g, 9, 8);
    span[FIRST_ARG] = span[FIRST_FN] = 8;
    span[8 * LEFT + 7] = 1;
    K.app_span = _mm512_loadu_si512(span);
    memset(span + 8 * NAME, 9, 8);
    span[FIRST_NAME] = 8;
    K.bind_span = _mm512_loadu_si512(span);
    /* How much less than `due` a number may be: that is above 2^31 if it is more, 0 for the own id, and of the other groups anything.
       It is ~0 for what is not looked at. */
    K.app_bound = DWORDS(~0u, P(DWORD(ARG), DWORD(FN), DWORD(OWN)), P(~0u >> 1, ~0u >> 1, 0));
    K.more_due = DWORDS(0, P(DWORD(ARG + 1), DWORD(FN + 1), DWORD(OWN), DWORD(OWN + 1)), P(ID_STEP, ID_STEP, ID_STEP, 2 * ID_STEP));
    u32 step[16] = {0};
    for (u32 g = 0; g <= OWN + 1; g++) step[DWORD(g)] = ID_STEP;
    step[DWORD(LEFT)] = 0 - ID_STEP;
    K.one_line = _mm512_loadu_si512(step);
    K.one_name = DWORDS(0, P(DWORD(NAME), OWN_NAME), P(1, 1));
    K.name_bound = DWORDS(~0u, P(DWORD(NAME), OWN_NAME), P(~0u >> 1, 0));
    K.two_lines = _mm512_add_epi32(K.one_line, K.one_line);
    u8 tens[64];
    for (u32 i = 0; i < 64; i++) tens[i] = i & 1 ? 1 : 10;
    tens[62] = 1; /* two lines have a 1 each */
    K.tens = _mm512_loadu_si512(tens);
    K.hundreds = _mm512_mask_set1_epi64(_mm512_set1_epi32(ID_STEP << 16 | 100 * ID_STEP), 1 << NAME, 0x0001006400010064); /* a name stays a number, the others become ids */
    K.myriads = _mm512_set1_epi64(10000ll << 32 | 1);
    /* The nodes: from the numbers, and at 16 and up from HeadShape.care on, or from K.app_words. */
    K.bind_places = DWORDS(16 + 5, P(3, 4, 5, 6, 7), P(DWORD(NAME), DWORD(ARG), DWORD(FN), DWORD(OWN), 16 + 4));
    K.app_words = DWORDS(0, P(1, 2), P(WORD(APP, 0), WORD(APP, 0) - (SHARED_NEW << 24) + (0xfeu << 24)));
    K.new_places = DWORDS(16, P(3, 4, 6, 7, 11, 12, 14, 15), P(DWORD(FN), DWORD(ARG), DWORD(OWN), 16 + 1, DWORD(FN + 1), DWORD(ARG + 1), DWORD(OWN + 1), 16 + 1));
    K.used_places = _mm512_mask_set1_epi32(K.new_places, 1 << 7, 16 + 2);
    /* Of the bytes of a second line, and at 64 and up of the first one. */
    u8 both[64];
    for (u32 i = 0; i < 64; i++) both[i] = (u8)(i >> 3 & 1 && i < 48 ? i - 8 : 64 + i);
    both[62] = 63;
    K.both = _mm512_loadu_si512(both);

    /* A place that no line has: LOW_ZERO everywhere is no digit, so nothing fits. */
    memset(app_shape, 0, sizeof app_shape);
    memset(head_shape, 0, sizeof head_shape);
    memset(rest_shape, 0, sizeof rest_shape);
    /* A constant has three numbers more in the words of ARG and ARG + 1. */
    memset(span, 0, sizeof span);
    memset(span, 9, 4 * MOST_US), memset(span + FIRST_US, 8, MOST_US);
    memset(span + 8 * OWN, 9, 8), memset(span + 8 * NAME, 9, 8);
    span[FIRST_NAME] = 8;
    span[CONST_NEXT] = span[CONST_COUNT] = 255;
    K.const_span = _mm512_loadu_si512(span);
    K.const_bound = DWORDS(~0u, P(DWORD(OWN), DWORD(NAME)), P(0, ~0u >> 1));
    K.const_hundreds = _mm512_mask_set1_epi64(_mm512_set1_epi32(1 << 16 | 100), 1 << OWN, 0x0004019000040190);
    K.const_myriads = _mm512_mask_set1_epi64(K.myriads, 1 << ARG | 1 << (ARG + 1), 1);
    K.const_nine = nines_of(0, 0, width == 9, 0);

    int fine = app_places(width, 0, 64) && const_shapes();
    prepare_text();
    K.app_bits = APP_BITS | ZERO_BITS;
    for (shapes_all = 0; shapes_all < 2; shapes_all++) {
        bind_layout(&l, &rest, (int)shapes_all, 40, 1, 1, 1);
        K.bind_text[shapes_all] = _mm512_loadu_si512(rest.text);
        K.head_bits[shapes_all] = HEAD_BITS(shapes_all, width) | ZERO_BITS;
        K.rest_bits[shapes_all] = REST_BITS(shapes_all) | ZERO_BITS;
        fine = fine && bind_shapes();
    }
    if (!fine) shapes_width = 0;
    __asm__("" : : "r"(&K) : "memory"); /* or Clang tests each time whether this ran */
    return fine;
}

/* Whether one of two masks has a bit. Clang would move both to other registers for it. */
INLINE int any_of(__mmask64 a, __mmask64 b) {
    int none;
    __asm__("kortestq %1, %2" : "=@ccz"(none) : "k"(a), "k"(b));
    return !none;
}
/* The same, of which Clang knows nothing and so leaves it in its register. */
INLINE __mmask64 kept(__mmask64 m) { __asm__("" : "+k"(m)); return m; }
INLINE __m256i kept8(__m256i x) { __asm__("" : "+v"(x)); return x; }
INLINE __m512i kept16(__m512i x) { __asm__("" : "+v"(x)); return x; }

/* Which of the 64 bytes at `p` are above '9', or below '0', of those in `seen`, and what `pick` takes from `low` and from these bytes. All
   have the text right from memory. Clang would load it first. */
INLINE __mmask64 above_nine_at(const u8 *p, __m512i nines, __mmask64 seen) {
    __mmask64 m;
    __asm__("vpcmpltub %2, %1, %0 %{%3%}" : "=k"(m) : "v"(nines), "m"(*(const __m512i_u *)p), "Yk"(seen));
    return m;
}
__attribute__((unused)) INLINE __mmask64 below_zero_at(const u8 *p, __m512i zeros, __mmask64 seen) {
    __mmask64 m;
    __asm__("vpcmpnleub %2, %1, %0 %{%3%}" : "=k"(m) : "v"(zeros), "m"(*(const __m512i_u *)p), "Yk"(seen));
    return m;
}
INLINE __m512i picked(__m512i low, __m512i pick, const u8 *p) {
    __asm__("vpermi2b %2, %1, %0" : "+v"(pick) : "v"(low), "m"(*(const __m512i_u *)p));
    return pick;
}
/* The same with the places of `x` for `low`, which this overwrites. */
INLINE __m512i picked_too(__m512i x, __m512i pick, const u8 *p) {
    __asm__("vpermt2b %2, %1, %0" : "+v"(x) : "v"(pick), "m"(*(const __m512i_u *)p));
    return x;
}

/* ---- names: all of a line up to S, from byte 4 on. The groups are other ones than above:

     0  the last 8 digits of N    1  the two before those, so that this is all of its 64 bits, with text around them
     6  P                         7  the own id, which is compared with the lower half of that group of `due`

   A `num` and a `str` line have their text in the same places. Where one lacks a character of the other, that comes from K.low. */
enum { NAME_NUM = 0, NAME_PRE = 6, NAME_OWN = 7, NAME_NEXT = 45, NAME_FIRST_PRE, NAME_FIRST_NUM }; /* at the first of these is how much there is */
static const u8 NAME_TEXT_AT[] = {8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42};
_Static_assert(sizeof NAME_CHARS - 1 <= sizeof NAME_TEXT_AT && LOW_NAMES + sizeof NAME_CHARS <= 64, "text of names");
#define NAME_BITS 0xdb6ce0400ull /* of the bytes above '9' behind the own id, what tells the shapes of these lines apart. Only a `str` line has the lowest */
#define IS_STR 64                /* which comes to this bit of an offset in name_shape */
#define MOST_NUM_DIGITS 10       /* there is no shape for more digits of N */
#define LEAST_NAME_WIDTH 5       /* for shorter ids templates are not worth making */
static __m512i name_shape[1 << 14];
/* For a text of that many bytes which of them count, and with that the last byte of its Str. */
static struct { __m256i care, end; } short_str[SHORT_STR];
static struct { __m256i quotes, slashes, spaces; } M;
static u32 names_width; /* what name_shape is for, or 0 */

/* The text of the line from byte `from` on. */
static u32 lay_name_text(u8 *pick, u64 *used, u32 from, const char *s) {
    for (; *s; s++) {
        u32 i = 0;
        while (NAME_CHARS[i] != *s || *used >> i & 1) i++;
        *used |= 1ull << i;
        pick[NAME_TEXT_AT[i]] = (u8)(64 + from++);
    }
    return from;
}
static u32 lay_name_digits(u8 *pick, u32 group, u32 first, u32 from, u32 n) {
    if (n > 1) pick[first] = (u8)(64 + from);
    for (u32 i = 0; i < n; i++) pick[i < 8 ? 8 * group + 7 - i : 8 * group + 19 - i] = (u8)(64 + from + n - 1 - i);
    return from + n;
}
/* What a line takes from K.low if it has nothing itself. */
static void blank_name(u8 *pick) {
    memset(pick, LOW_ZERO, 64);
    for (u32 i = 0; i < sizeof NAME_CHARS - 1; i++) pick[NAME_TEXT_AT[i]] = (u8)(LOW_NAMES + i);
    memset(pick + 8 * NAME_NUM, LOW_DIGIT, 8);
    memset(pick + 8 * NAME_NUM + 10, LOW_DIGIT, 2);
    memset(pick + 8 * NAME_PRE, LOW_DIGIT, 16);
    pick[NAME_FIRST_PRE] = pick[NAME_FIRST_NUM] = LOW_ONE;
}
/* The line with n digits of N and m of P, or with S for n = 0. */
static void fill_name(u32 at, u32 n, u32 m) {
    static u8 pick[64];
    static u32 is; /* a `str` line has many entries, one after the other */
    const u32 now = names_width << 16 | n << 8 | m;
    if (is != now) {
        is = now;
        u64 used = 0;
        blank_name(pick);
        u32 to = lay_name_digits(pick, NAME_OWN, NAME_NEXT, lay_name_text(pick, &used, 0, "\":"), names_width);
        if (n) {
            to = lay_name_digits(pick, NAME_NUM, NAME_FIRST_NUM, lay_name_text(pick, &used, to, ",\"num\":{\"i\":"), n);
            to = lay_name_digits(pick, NAME_PRE, NAME_FIRST_PRE, lay_name_text(pick, &used, to, ",\"pre\":"), m);
            to = lay_name_text(pick, &used, to, "}}\n");
        } else {
            to = lay_name_digits(pick, NAME_PRE, NAME_FIRST_PRE, lay_name_text(pick, &used, to, ",\"str\":{\"pre\":"), m);
            to = lay_name_text(pick, &used, to, ",\"str\":\"");
        }
        pick[NAME_NEXT] = (u8)(4 + to);
    }
    name_shape[at] = _mm512_loadu_si512(pick);
}
/* For own ids of that many digits, of which there are none if this makes no templates. */
static void prepare_names(u32 width) {
    static u8 used[1 << 11];
    memset(used, 0, sizeof used);
    used[0] = 1; /* what is at 0 fits nothing, and K.name_bits may be 0 */
    memset(name_shape, 0, sizeof name_shape);
    names_width = width;
    const u64 bits = NAME_BITS << (2 + width);
    int fine = width >= LEAST_NAME_WIDTH && width <= MAX_NAME_DIGITS;
    for (u32 m = 1; fine && m <= MAX_NAME_DIGITS; m++) {
        for (u32 n = 0; fine && n <= MOST_NUM_DIGITS; n++) {
            Text t = {0};
            put(&t, "\":"); digits(&t, width);
            if (n) { put(&t, ",\"num\":{\"i\":"); digits(&t, n); put(&t, ",\"pre\":"); digits(&t, m); put(&t, "}}\n"); }
            else { put(&t, ",\"str\":{\"pre\":"); digits(&t, m); put(&t, ",\"str\":\""); }
            fine = each_place(&t, 64, bits, 0, used, fill_name, n, m);
        }
    }
    K.name_bits = fine ? bits | 7 : 0;
}
/* What does not depend on how long the ids of names are. */
static void prepare_text(void) {
    u8 pick[64], text[64], span[64] = {0}, low[64];
    memcpy(low, &K.low, 64);
    blank_name(pick);
    for (u32 i = 0; i < 64; i++) text[i] = low[pick[i]], span[i] = pick[i] == LOW_DIGIT ? 9 : pick[i] == LOW_ONE ? 8 : 0;
    span[NAME_NEXT] = 255;
    K.name_text = _mm512_loadu_si512(text);
    K.name_span = _mm512_loadu_si512(span);
    K.name_tens = _mm512_set1_epi16(0x010a);
    K.name_hundreds = _mm512_set1_epi32(1 << 16 | 100);
    K.name_myriads = _mm512_mask_set1_epi64(_mm512_set1_epi64(10000ll << 32 | 1), 1 << (NAME_NUM + 1), 100000000);
    M.quotes = _mm256_set1_epi8('"');
    M.slashes = _mm256_set1_epi8('\\');
    M.spaces = _mm256_set1_epi8(' ');
    for (u32 n = 0; n < SHORT_STR; n++) {
        u8 care[32] = {0}, end[32] = {[SHORT_STR - 1] = (u8)(n + 128)};
        memset(care, 255, n);
        memcpy(&short_str[n].care, care, 32);
        memcpy(&short_str[n].end, end, 32);
    }
}

/* Operations on `x` and what is at `c`. Clang would have that in a register, of which the lines with an expression need all. */
#define AND_MEMORY(y, op, x, c) __asm__(op " %1, %2, %0" : "=v"(y) : "m"(*(c)), "v"(x))
#define MASK_MEMORY(k, op, seen, x, c) __asm__(op " %1, %2, %0%{%3%}" : "=k"(k) : "m"(*(c)), "v"(x), "Yk"(seen))

/* Makes the name with the text at `q` after `pre`, and returns the next line. 0 if that is for name_line. */
INLINE const u8 *short_name(Out *o, const u8 *q, u32 pre) {
    const __m256i v = _mm256_loadu_si256((const void *)q);
    __mmask32 plain = ~0u; /* neither the end of S, nor an escape, nor a byte below 32 or above 127 */
    MASK_MEMORY(plain, "vpcmpneqb", plain, v, &M.quotes);
    MASK_MEMORY(plain, "vpcmpneqb", plain, v, &M.slashes);
    MASK_MEMORY(plain, "vpcmpnltb", plain, v, &M.spaces);
    const u32 n = (u32)_tzcnt_u32(~_cvtmask32_u32(plain));
    if (n >= SHORT_STR || load4(q + n) != ('"' | '}' << 8 | '}' << 16 | '\n' << 24)) return 0;
    if (may_be_known(o, pre, n)) return 0;
    const u32 at = o->strs_len;
    if (!add_name(o, pre, at << 1 | 1, str_name_hash(pre, q, n))) return 0;
    o->strs_len = at + 1;
    __m256i text;
    AND_MEMORY(text, "vpandd", v, &short_str[n].care);
    AND_MEMORY(text, "vpord", text, &short_str[n].end);
    _mm256_storeu_si256((void *)(o->str_at + at), text); /* the next one has room, see read_owned, and nothing yet */
    return q + n + 4;
}

/* What load4 has of the beginning of a line. */
#define BEGINS(a, b, c, d) ((u32)(d) << 24 | (c) << 16 | (b) << 8 | (a))
#define APP_BEGINS BEGINS('{', '"', 'a', 'p')
#define LAM_BEGINS BEGINS('{', '"', 'i', 'e') /* or a `let` or a projection */
#define ALL_BEGINS BEGINS('{', '"', 'f', 'o')
#define NAME_BEGINS BEGINS('{', '"', 'i', 'n')

#if !defined(PLAIN_C) && defined(__clang__) /* GCC has no room for so many operands */
#define APP_PAIRS 1
#if defined(__PIC__) || defined(__PIE__)
#error "the asm for AVX-512 has absolute addresses: compile with -fno-pie, and link with -no-pie"
#endif
/* Applications and binders for as long as nothing else comes: what app_node and binder_node do. It is all one piece of asm, as each way
   in and out takes about 30 instructions, and on Mathlib there is a binder after every 6 applications.

   Two applications that follow each other are done together. Their numbers share the multiplications and all comparisons, one jump goes
   to the code for what they are made of, and what a line has from the one before it needs neither its number nor a load. That jump has a
   copy of its own after each of these pieces of code. They are named

     S_1_2    S is `new` where the expression before the first line has no earlier copy: then one that has it as a part has none either,
              and is not looked for. It is `copy` where that has one, which is in `d` then, or is a variable. `1` says what
              is before the first line in it: IN_ARG, IN_FN or IN_NONE, where S makes no difference. `2` is the same for the second line

   and each has the search for the first line, for the second one, both or neither, whose names these are with 1 or 2 added. Two parts
   that are both the line before are too rare for a piece of code, and so are left to the C code for one line. The odd line of a run and
   a binder have pieces for one line, named in the same way.

   What the operands are:
     xs, copies, beyond   Tables
     before               the id before the first line's, times ID_STEP; `before` where it comes in and goes out
     p                    where the first line begins, and later the next one
     due                  what the numbers may be at most, see above; for the next lines after the jump
     x, y, w              the text of either line less what it has to be, and the numbers of both, and later the two nodes, in `w` and `y`
     i, j                 the entries of app_shape, or of head_shape and rest_shape; then the parts `arg` and `fn` of the second line
     a, f                 the same of the first line
     d                    of the last expression, where that has an earlier copy
     l, r, key, at        what variables two parts have, and the key of an entry and its place in `copies`
   All else is constant. More of it could be operands in memory: that is 0.04% fewer instructions on Mathlib, but reading then takes 3% longer.
   In the end `at` says why: OTHER if the next line is something else or for the C code to look at, and ODD_APPS, ODD_APP or ODD_BINDER if
   one has ODD, with p and due after it but `before` as it was, and with the nodes made but for that. `asm goto` would save the jump on these,
   but Clang 23 loses its outputs on the way to a label when it has to move them to other registers. */
#define ONE_TEXT(AT, X)                                                                                                         \
    "vpcmpltub (%[p]), %[nines], %[bad]%{%[seen]%}\n\t"                                                                         \
    "kmovq %[bad], %q[" AT "]\n\t"                                                                                              \
    "pextq %[bits], %q[" AT "], %q[" AT "]\n\t"                                                                                 \
    "vmovdqa64 %c[shapes](,%q[" AT "],8), %g[" X "]\n\t"                                                                        \
    "vpermi2b (%[p]), %[low], %g[" X "]\n\t"                                                                                    \
    "addq %c[shapes]+%c[skip](,%q[" AT "],8), %[p]\n\t"                                                                         \
    "vpsubb %[text], %g[" X "], %g[" X "]\n\t"
#define TWO_LINES(S, NINE)                                                                                                      \
    ONE_TEXT("i", "x") ONE_TEXT("j", "y")                                                                                       \
    "vpmaxub %g[x], %g[y], %g[w]\n\t"                                                                                           \
    "vpcmpnleub %[span], %g[w], %[bad]\n\t"                                                                                     \
    "vpermt2b %g[x], %[both], %g[y]\n\t"                                                                                        \
    "vpmaddubsw %[tens], %g[y], %g[w]\n\t"                                                                                      \
    "vpmaddwd %[hundreds], %g[w], %g[w]\n\t"                                                                                    \
    "vpmullq %[myriads], %g[w], %g[w]\n\t"                                                                                      \
    NINE(APP_NINES)                                                                                                             \
    "vpcmpnleud %[due], %g[w], %[late]%{%[upper]%}\n\t"                                                                         \
    "kortestq %[bad], %[late]\n\t"                                                                                              \
    "jne .Lone_" S "%=\n\t"                                                                                                     \
    "vpcmpnltuq %[due], %g[w], %[late]%{%[ids]%}\n\t" /* which are what is due: nothing is more, and lower halves are 0 there */\
    "vpaddd %[two_lines], %[due], %[due]\n\t"                                                                                   \
    "kmovb %[late], %k[at]\n\t"                                                                                                 \
    "jmpq *.Lto_" S "%=(,%q[at],8)\n"
/* A field of the last expression, and of the two new ones. */
#define LAST(FIELD) #FIELD "(%[xs],%[before],8)"
#define NEW_1(FIELD) #FIELD "+32(%[xs],%[before],8)"
#define NEW_2(FIELD) #FIELD "+64(%[xs],%[before],8)"
#define OF(REG, FIELD) #FIELD "(%[xs],%q[" REG "],8)"
#define FROM_PART(PART, NODE) "vpternlogd $0xf8, " PART ", %[from_part], %t[" NODE "]\n\t"
#define MARK(PART) "sarb " PART "\n\t"
/* What is before a line is its arg, its fn or none of both. The code for a line is named after one of these three, and that picks what is for it. */
#define IN_ARG(ARG_TEXT, FN_TEXT, NONE_TEXT) ARG_TEXT
#define IN_FN(ARG_TEXT, FN_TEXT, NONE_TEXT) FN_TEXT
#define IN_NONE(ARG_TEXT, FN_TEXT, NONE_TEXT) NONE_TEXT
/* A part that is not the line before, from the numbers or the node: its place, times 4. */
#define PART(AT, NODE, REG) "vpextrd $" AT ", %x[" NODE "], %k[" REG "]\n\t"
#define ARG_OF(LINE, AT, A) LINE("", PART(AT, "w", A), PART(AT, "w", A))
#define FN_OF(LINE, NODE, F) LINE(PART("3", NODE, F), "", PART("3", NODE, F))
/* The operands with field 0 or 31 of one part, which is the line before if that is any, and of the other. */
#define ONE_PART(LINE, BEFORE, F, FIELD) LINE(BEFORE, BEFORE, OF(F, FIELD))
#define OTHER_PART(LINE, F, A, FIELD) LINE(OF(F, FIELD), OF(A, FIELD), OF(A, FIELD))
#define FROM_PARTS(LINE, BEFORE, F, A, NODE) FROM_PART(ONE_PART(LINE, BEFORE, F, 0), NODE) FROM_PART(OTHER_PART(LINE, F, A, 0), NODE)
#define MARK_FIRST(ONE) MARK(ONE_PART(ONE, LAST(31), "f", 31)) MARK(OTHER_PART(ONE, "f", "a", 31))
#define TWO_NODES(ONE, TWO)                                                                                                     \
    ARG_OF(ONE, "1", "a") ARG_OF(TWO, "3", "i")                                                                                 \
    "vpermt2d %[words], " TWO("%[used_places]", "%[used_places]", "%[new_places]") ", %g[w]\n\t"                                \
    "vextracti64x4 $1, %g[w], %t[y]\n\t"                                                                                        \
    FN_OF(ONE, "w", "f") FN_OF(TWO, "y", "j") FROM_PARTS(ONE, LAST(0), "f", "a", "w") FROM_PARTS(TWO, "%t[w]", "j", "i", "y")   \
    "vmovdqu %t[w], " NEW_1(0) "\n\t"                                                                                           \
    "vmovdqu %t[y], " NEW_2(0) "\n\t"                                                                                           \
    /* Whether one has ODD: the second line has that from the first one, if that is in it. Other dwords have no such high bit. */ \
    TWO("vtestpd %x[y], %x[y]\n\t", "vtestpd %x[y], %x[y]\n\t", "vorpd %x[w], %x[y], %x[x]\n\tvtestpd %x[x], %x[x]\n\t")        \
    "jne .Lodd_apps%=\n\t"                                                                                                      \
    MARK_FIRST(ONE) TWO("", "", MARK(OF("j", 31))) MARK(OTHER_PART(TWO, "j", "i", 31)) /* used_places has marked the first line */
/* The key of a line, for which F and A get what its parts are copies of. */
#define FIRST_OF(REG) "movslq " OF(REG, 24) ", %q[" REG "]\n\t"
#define KEY_OF(F, A) "imulq %[key_by], %q[" F "], %q[key]\n\tleaq %c[key_from](%q[key],%q[" A "]), %q[key]\n\t"
/* find_copy, up to where the first place has something else. */
#define LOOK(ID, NEW, INFO_F, INFO_A, KEY)                                                                                      \
    "movq " INFO_F ", %q[l]\n\t"                                                                                                \
    "movq " INFO_A ", %q[r]\n\t"                                                                                                \
    KEY                                                                                                                         \
    "pextq " NEW(0) ", %q[l], %q[l]\n\t"                                                                                        \
    "pextq " NEW(0) ", %q[r], %q[r]\n\t"                                                                                        \
    "andnq %q[key], %[beyond], %q[at]\n\t"                                                                                      \
    "cmpq %q[key], 16(%[copies],%q[at],8)\n\t"                                                                                  \
    "jne .Lother_" ID "%=\n\t"                                                                                                  \
    "cmpq %q[l], (%[copies],%q[at],8)\n\t"                                                                                      \
    "jne .Lagain_" ID "%=\n\t"                                                                                                  \
    "cmpq %q[r], 8(%[copies],%q[at],8)\n\t"                                                                                     \
    "jne .Lagain_" ID "%=\n"                                                                                                    \
    ".Lfound_" ID "%=:\n\t"                                                                                                     \
    "movl 24(%[copies],%q[at],8), %k[d]\n\t"                                                                                    \
    "movl %k[d], " NEW(24) "\n"                                                                                                 \
    ".Lhas_" ID "%=:\n\t"
/* The same for the first line and for the second one. The line before has in `d` what it is a copy of. */
#define LOOK_FOR(ID, LINE, NEW, BEFORE, F, A)                                                                                   \
    LOOK(ID, NEW, LINE(OF(F, 0), BEFORE, OF(F, 0)), LINE(BEFORE, OF(A, 0), OF(A, 0)),                                           \
         LINE(FIRST_OF(F), FIRST_OF(A), FIRST_OF(F) FIRST_OF(A)) KEY_OF(LINE(F, "d", F), LINE("d", A, A)))
#define LOOK_1(ID, ONE) LOOK_FOR(ID "1", ONE, NEW_1, LAST(0), "f", "a")
#define LOOK_2(ID, TWO) LOOK_FOR(ID "2", TWO, NEW_2, NEW_1(0), "j", "i")
/* find_behind, where LATER is what the later part is a copy of. An application right after that has it as this part only if it has
   LATER itself there, as nothing before that is a copy of it. The other part is a copy of OTHER. */
#define BEHIND(ID, NEW, KIND, LATER, OTHER, AT_LATER, AT_OTHER, LATER_BITS, OTHER_BITS, LATER_OWN, OTHER_OWN)                   \
    "cmpb %[" #KIND "], " OF(LATER, 62) "\n\t"                                                                                  \
    "jne .Lnone_" ID "%=\n\t"                                                                                                   \
    "cmpl %k[" LATER "], " OF(LATER, AT_LATER) "\n\t"                                                                           \
    "jne .Lnone_" ID "%=\n\t"                                                                                                   \
    "movl " OF(LATER, AT_OTHER) ", %k[l]\n\t"                                                                                   \
    "cmpl %k[" OTHER "], " OF("l", 24) "\n\t"                                                                                   \
    "jne .Lnone_" ID "%=\n\t"                                                                                                   \
    "movq " OF("l", 0) ", %q[l]\n\t"                                                                                            \
    "testq %q[l], %q[l]\n\t"                                                                                                    \
    "js .Lnone_" ID "%=\n\t"                                                                                                    \
    OTHER_OWN                                                                                                                   \
    "pextq " OF(LATER, 32) ", %q[l], %q[l]\n\t"                                                                                 \
    "cmpq %q[l], " OTHER_BITS "(%[copies],%q[at],8)\n\t"                                                                        \
    "jne .Lnone_" ID "%=\n\t"                                                                                                   \
    "movq " OF(LATER, 0) ", %q[l]\n\t"                                                                                          \
    LATER_OWN                                                                                                                   \
    "pextq " OF(LATER, 32) ", %q[l], %q[l]\n\t"                                                                                 \
    "cmpq %q[l], " LATER_BITS "(%[copies],%q[at],8)\n\t"                                                                        \
    "jne .Lnone_" ID "%=\n\t"                                                                                                   \
    "leal %c[id_step](%q[" LATER "]), %k[d]\n\t"                                                                                \
    "movl %k[d], 24(%[copies],%q[at],8)\n\t"                                                                                    \
    "movl %k[d], " NEW(24) "\n\t"                                                                                               \
    "jmp .Lhas_" ID "%=\n"
/* The rest of find_copy, with put_copy. OWN is how far the line's own id is from `before`, and AFTER what comes if it has no earlier copy. */
#define LOOK_ON(ID, NEW, F, A, F_BEHIND, A_BEHIND, OWN, AFTER)                                                                  \
    ".Lagain_" ID "%=:\n\t"                                                                                                     \
    "addq $4, %q[at]\n\t"                                                                                                       \
    "andnq %q[at], %[beyond], %q[at]\n\t"                                                                                       \
    "cmpq %q[key], 16(%[copies],%q[at],8)\n\t"                                                                                  \
    "jne .Lother_" ID "%=\n\t"                                                                                                  \
    "cmpq %q[l], (%[copies],%q[at],8)\n\t"                                                                                      \
    "jne .Lagain_" ID "%=\n\t"                                                                                                  \
    "cmpq %q[r], 8(%[copies],%q[at],8)\n\t"                                                                                     \
    "je .Lfound_" ID "%=\n\t"                                                                                                   \
    "jmp .Lagain_" ID "%=\n"                                                                                                    \
    ".Lother_" ID "%=:\n\t"                                                                                                     \
    "cmpl $0, 24(%[copies],%q[at],8)\n\t"                                                                                       \
    "jne .Lagain_" ID "%=\n\t"                                                                                                  \
    "incq %[linked]\n\t"                                                                                                        \
    "movq %q[l], (%[copies],%q[at],8)\n\t"                                                                                      \
    "movq %q[r], 8(%[copies],%q[at],8)\n\t"                                                                                     \
    "movq %q[key], 16(%[copies],%q[at],8)\n\t"                                                                                  \
    "cmpl %k[" A "], %k[" F "]\n\t"                                                                                             \
    "jl .Lin_arg_" ID "%=\n\t"                                                                                                  \
    "testl %k[" F "], %k[" F "]\n\t" /* both are variables, and expression 0 is no application */                               \
    "js .Lnone_" ID "%=\n\t"                                                                                                    \
    F_BEHIND                                                                                                                    \
    ".Lin_arg_" ID "%=:\n\t"                                                                                                    \
    A_BEHIND                                                                                                                    \
    ".Lnone_" ID "%=:\n\t"                                                                                                      \
    "leal " OWN "*%c[id_step](%[before]), %k[l]\n\t"                                                                            \
    "movl %k[l], 24(%[copies],%q[at],8)\n\t"                                                                                    \
    AFTER
#define LOOK_ON_APP(ID, NEW, F, A, OWN, AFTER)                                                                                  \
    LOOK_ON(ID, NEW, F, A, BEHIND(ID, NEW, app, F, A, 44, 48, "0", "8", "", ""), BEHIND(ID, NEW, app, A, F, 48, 44, "8", "0", "", ""), OWN, AFTER)
#define LOOK_ON_1(ID, ONE, AFTER) LOOK_ON_APP(ID "1", NEW_1, ONE("f", "d", "f"), ONE("d", "a", "a"), "1", AFTER)
#define LOOK_ON_2(ID, TWO) LOOK_ON_APP(ID "2", NEW_2, TWO("j", "d", "j"), TWO("d", "i", "i"), "2", GO_ON "jmp .Lapp_new%=\n")
#define GO_ON "addq $2*%c[id_step], %[before]\n\t"

/* The nine pieces for IN_NONE and `copy`, the last three of `new` and the others of it. Where the second line has the first one in it and
   that is new, nothing is left to do. */
#define PIECE(S, ONE, TWO, AFTER, NINE)                                                                                         \
    ".L" #S "_" #ONE "_" #TWO "%=:\n\t"                                                                                         \
    TWO_NODES(ONE, TWO)                                                                                                         \
    LOOK_1(#S "_" #ONE "_" #TWO, ONE)                                                                                           \
    ".Lsecond_" #S "_" #ONE "_" #TWO "%=:\n\t"                                                                                  \
    LOOK_2(#S "_" #ONE "_" #TWO, TWO)                                                                                           \
    GO_ON TWO_LINES("copy", NINE)                                                                                               \
    LOOK_ON_1(#S "_" #ONE "_" #TWO, ONE, AFTER)                                                                                 \
    LOOK_ON_2(#S "_" #ONE "_" #TWO, TWO)
#define SECOND_NEW GO_ON "jmp .Lapp_new%=\n"
#define PIECES(S, ONE, NINE)                                                                                                    \
    PIECE(S, ONE, IN_FN, SECOND_NEW, NINE)                                                                                      \
    PIECE(S, ONE, IN_ARG, SECOND_NEW, NINE)                                                                                     \
    PIECE(S, ONE, IN_NONE, "jmp .Lsecond_" #S "_" #ONE "_IN_NONE%=\n", NINE)
#define PIECES_NEW(ONE, NINE)                                                                                                   \
    ".Lnew_" #ONE "_IN_FN%=:\n\t" TWO_NODES(ONE, IN_FN) GO_ON TWO_LINES("new", NINE)                                            \
    ".Lnew_" #ONE "_IN_ARG%=:\n\t" TWO_NODES(ONE, IN_ARG) GO_ON TWO_LINES("new", NINE)                                          \
    ".Lnew_" #ONE "_IN_NONE%=:\n\t" TWO_NODES(ONE, IN_NONE) LOOK_2("new_" #ONE "_IN_NONE", IN_NONE) GO_ON TWO_LINES("copy", NINE) \
    LOOK_ON_2("new_" #ONE "_IN_NONE", IN_NONE)
/* Where to go: a bit each for the first line's arg and fn, bit 0 and 2, and for the second one's, 1 and 3, if that is the line before. The own ids are 4 and 5. */
#define ENTRIES(S)                                                                                                              \
    ".Lto_" #S "%=:\n\t.rept 0x30\n\t.quad .Lno%=\n\t.endr\n\t"                                                                 \
    ".quad .Lany_IN_NONE_IN_NONE%=, .L" #S "_IN_ARG_IN_NONE%=, .Lany_IN_NONE_IN_ARG%=, .L" #S "_IN_ARG_IN_ARG%=\n\t"            \
    ".quad .L" #S "_IN_FN_IN_NONE%=, .Lno%=, .L" #S "_IN_FN_IN_ARG%=, .Lno%=\n\t"                                               \
    ".quad .Lany_IN_NONE_IN_FN%=, .L" #S "_IN_ARG_IN_FN%=, .Lno%=, .Lno%=\n\t"                                                  \
    ".quad .L" #S "_IN_FN_IN_FN%=, .Lno%=, .Lno%=, .Lno%=\n\t"
enum { OTHER, ODD_APPS, ODD_APP, ODD_BINDER }; /* why it ends */
#define LEAVE(LABEL, WHY) ".L" #LABEL "%=:\n\tmovl %[" #WHY "], %k[at]\n\tjmp .Lend%=\n"
#define BACK(AT, SHAPES, NEXT) "subq %c[" SHAPES "]+%c[" NEXT "](,%q[" AT "],8), %[p]\n\t"
#define BACK_2 BACK("i", "shapes", "skip") BACK("j", "shapes", "skip")
/* On to the next line if it is of this kind, with S as above. After each kind that comes first which most often does. */
#define IF_NEXT(KIND, S) "cmpl %[" #KIND "_begins], (%[p])\n\tje .L" #KIND "_" #S "%=\n\t"
#define AFTER_app(S) IF_NEXT(lam, S) IF_NEXT(all, S) "jmp .Lother%=\n"
#define AFTER_lam(S) IF_NEXT(lam, S) IF_NEXT(app, S) IF_NEXT(all, S) "jmp .Lother%=\n"
#define AFTER_all(S) IF_NEXT(all, S) IF_NEXT(app, S) IF_NEXT(lam, S) "jmp .Lother%=\n"
#define LINES_ASM(NINE)                                                                                                         \
    "movslq " LAST(24) ", %q[d]\n\t"                                                                                            \
    "cmpl %k[before], %k[d]\n\t"                                                                                                \
    "je .Lfrom_new%=\n\t"                                                                                                       \
    IF_NEXT(app, copy) AFTER_app(copy)                                                                                          \
    ".Lfrom_new%=:\n\t"                                                                                                         \
    IF_NEXT(app, new) AFTER_app(new)                                                                                            \
    ".Lapp_copy%=:\n\t"                                                                                                         \
    TWO_LINES("copy", NINE)                                                                                                     \
    ".pushsection .rodata,\"a\",@progbits\n\t"                                                                                  \
    ".p2align 3\n"                                                                                                              \
    ENTRIES(new) ENTRIES(copy) ONE_ENTRIES(new) ONE_ENTRIES(copy)                                                               \
    BINDER_ENTRIES(lam, new) BINDER_ENTRIES(lam, copy) BINDER_ENTRIES(all, new) BINDER_ENTRIES(all, copy)                       \
    ".popsection\n"                                                                                                             \
    ".Lapp_new%=:\n\t"                                                                                                          \
    TWO_LINES("new", NINE)                                                                                                      \
    PIECES_NEW(IN_FN, NINE) PIECES_NEW(IN_ARG, NINE)                                                                            \
    PIECES(copy, IN_FN, NINE) PIECES(copy, IN_ARG, NINE) PIECES(any, IN_NONE, NINE)                                             \
    ".Lno%=:\n\t"                                                                                                               \
    "vpsubd %[two_lines], %[due], %[due]\n"                                                                                     \
    ".Lno_app%=:\n\t"                                                                                                           \
    BACK_2                                                                                                                      \
    LEAVE(other, OTHER) LEAVE(odd_apps, ODD_APPS) LEAVE(odd_app, ODD_APP) LEAVE(odd_binder, ODD_BINDER)                         \
    ONE_LINES                                                                                                                   \
    BINDERS(lam, AFTER_lam, NINE) BINDERS(all, AFTER_all, NINE)                                                                 \
    ".Lend%=:"
/* The first line alone, where the second one is something else: mostly the last of an odd number of them. The numbers of the
   first one are right in `w` all the same. LEFT is not, as that is for two. */
#define ONE_LINE(S)                                                                                                             \
    ".Lone_" #S "%=:\n\t"                                                                                                       \
    "vpcmpnleub %[span], %g[x], %[bad]\n\t"                                                                                     \
    "kortestq %[bad], %[bad]\n\t" /* every other time there is not even one */                                                  \
    "jne .Lnone_" #S "%=\n\t"                                                                                                   \
    "vpcmpnleud %[due], %g[w], %[late]%{%[first_upper]%}\n\t"                                                                   \
    "cmpq %[stop], %[before]\n\t"                                                                                               \
    "je .Lno_app%=\n\t"                                                                                                         \
    "kortestw %[late], %[late]\n\t"                                                                                             \
    "jne .Lno_app%=\n\t"                                                                                                        \
    "vpcmpnltuq %[due], %g[w], %[late]%{%[first_ids]%}\n\t"                                                                     \
    "kmovb %[late], %k[at]\n\t"                                                                                                 \
    "jmpq *.Lone_to_" #S "%=(,%q[at],8)\n"                                                                                      \
    ".Lnone_" #S "%=:\n\t"                                                                                                      \
    BACK_2 AFTER_app(S)
#define ONE_NODE(ONE)                                                                                                           \
    "vpaddd %[one_line], %[due], %[due]\n\t"                                                                                    \
    BACK("j", "shapes", "skip")                                                                                                 \
    ARG_OF(ONE, "1", "a") "vpermt2d %[words], %[new_places], %g[w]\n\t" FN_OF(ONE, "w", "f") FROM_PARTS(ONE, LAST(0), "f", "a", "w") \
    "vmovdqu %t[w], " NEW_1(0) "\n\t"                                                                                           \
    "vtestpd %x[w], %x[w]\n\t"                                                                                                  \
    "jne .Lodd_app%=\n\t"                                                                                                       \
    MARK_FIRST(ONE)
#define ONE_ON(AFTER, S) "addq $%c[id_step], %[before]\n\t" AFTER(S)
#define ONE_PIECE(S, ONE)                                                                                                       \
    ".Lone_" #S "_" #ONE "%=:\n\t" ONE_NODE(ONE) LOOK_1("one_" #S "_" #ONE, ONE) ONE_ON(AFTER_app, copy) LOOK_ON_1("one_" #S "_" #ONE, ONE, ONE_ON(AFTER_app, new))
#define ONE_ENTRIES(S)                                                                                                          \
    ".Lone_to_" #S "%=:\n\t.rept 0x10\n\t.quad .Lno_app%=\n\t.endr\n\t"                                                         \
    ".quad .Lone_any_IN_NONE%=, .Lone_" #S "_IN_ARG%=, .Lno_app%=, .Lno_app%=, .Lone_" #S "_IN_FN%=, .Lno_app%=\n\t"
#define ONE_LINES                                                                                                               \
    ONE_LINE(new) ".Lone_new_IN_FN%=:\n\t" ONE_NODE(IN_FN) ONE_ON(AFTER_app, new) ".Lone_new_IN_ARG%=:\n\t" ONE_NODE(IN_ARG) ONE_ON(AFTER_app, new) \
    ONE_LINE(copy) ONE_PIECE(copy, IN_FN) ONE_PIECE(copy, IN_ARG) ONE_PIECE(any, IN_NONE)
/* A binder, as BINDER and binder_node do it, where KIND is lam or all. Its type takes the place of an application's arg and its body that of
   the fn. The code for it goes by S and by what is before it, as above. */
#define BINDER_LINE(KIND, S, NINE)                                                                                              \
    ".L" #KIND "_" #S "%=:\n\t"                                                                                                 \
    "vpcmpnleub 4(%[p]), %[zeros], %[bad]%{%[seen]%}\n\t"                                                                       \
    "kmovq %[bad], %q[i]\n\t"                                                                                                   \
    "pextq %[" #KIND "_head_bits], %q[i], %q[i]\n\t"                                                                            \
    "kmovq %c[" #KIND "_heads]+%c[care](,%q[i],8), %[late]\n\t"                                                                 \
    "vmovdqa64 %c[" #KIND "_heads]+%c[head_text](,%q[i],8), %g[y]\n\t"                                                          \
    "vpcmpneqb 4(%[p]), %g[y], %[late]%{%[late]%}\n\t"                                                                          \
    "vmovdqa64 %c[" #KIND "_heads](,%q[i],8), %g[x]\n\t"                                                                        \
    "vpermi2b 4(%[p]), %[low], %g[x]\n\t"                                                                                       \
    "addq %c[" #KIND "_heads]+%c[head_next](,%q[i],8), %[p]\n\t"                                                                \
    "vpcmpltub (%[p]), %[nines], %[bad]%{%[seen]%}\n\t"                                                                         \
    "kmovq %[bad], %q[j]\n\t"                                                                                                   \
    "pextq %[" #KIND "_rest_bits], %q[j], %q[j]\n\t"                                                                            \
    "vmovdqa64 %c[" #KIND "_rests](,%q[j],8), %g[y]\n\t"                                                                        \
    "vpermt2b (%[p]), %g[y], %g[x]\n\t"                                                                                         \
    "vpsubb %[" #KIND "_text], %g[x], %g[x]\n\t"                                                                                \
    "addq %c[" #KIND "_rests]+%c[rest_next](,%q[j],8), %[p]\n\t"                                                                \
    "vpmaddubsw %[tens], %g[x], %g[w]\n\t"                                                                                      \
    "vpmaddwd %[hundreds], %g[w], %g[w]\n\t"                                                                                    \
    "vpmullq %[myriads], %g[w], %g[w]\n\t"                                                                                      \
    NINE(BINDER_NINES(#KIND))                                                                                                   \
    "vpcmpnleub %[bind_span], %g[x], %[bad]\n\t"                                                                                \
    "korq %[late], %[bad], %[bad]\n\t"                                                                                          \
    "vpcmpnleud %[due], %g[w], %[late]%{%[upper]%}\n\t" /* the groups of a second line have a first digit at most, and `due` has ids there */ \
    "kortestq %[bad], %[late]\n\t"                                                                                              \
    "jne .Lno_" #KIND "%=\n\t"                                                                                                  \
    "vpcmpnltuq %[due], %g[w], %[late]%{%[first_ids]%}\n\t"                                                                     \
    "kmovb %[late], %k[at]\n\t"                                                                                                 \
    "jmpq *.L" #KIND "_to_" #S "%=(,%q[at],8)\n"
#define BINDER_ENTRIES(KIND, S)                                                                                                 \
    ".L" #KIND "_to_" #S "%=:\n\t.rept 0x10\n\t.quad .Lno_" #KIND "%=\n\t.endr\n\t"                                             \
    ".quad .L" #KIND "_any_IN_NONE%=, .L" #KIND "_" #S "_IN_ARG%=, .Lno_" #KIND "%=, .Lno_" #KIND "%=, .L" #KIND "_" #S "_IN_FN%=, .Lno_" #KIND "%=\n\t"
#define TYPE_AT(ONE, FIELD) ONE(LAST(FIELD), OF("a", FIELD), OF("a", FIELD))
#define BODY_AT(ONE, FIELD) ONE(OF("f", FIELD), LAST(FIELD), OF("f", FIELD))
#define BODY_PART "vextracti128 $1, %t[w], %x[x]\n\tvpextrd $1, %x[x], %k[f]\n\t"
#define BINDER_NODE(KIND, ONE)                                                                                                  \
    ARG_OF(ONE, "1", "a") ONE(BODY_PART, "", BODY_PART)                                                                         \
    "vpermt2d %c[" #KIND "_heads]+%c[care](,%q[i],8), %[bind_places], %g[w]\n\t"                                                \
    FROM_PART(TYPE_AT(ONE, 0), "w")                                                                                             \
    "vpmultishiftqb " BODY_AT(ONE, 0) ", %[shifts], %t[x]\n\t"                                                                  \
    "vpternlogd $0xf8, %t[x], %[from_body], %t[w]\n\t"                                                                          \
    "vmovdqu %t[w], " NEW_1(0) "\n\t"                                                                                           \
    "vpaddd %[one_line], %[due], %[due]\n\t"                                                                                    \
    "cmpb $63, " NEW_1(7) "\n\t"                                                                                                \
    "ja .Lodd_binder%=\n\t"                                                                                                     \
    MARK(TYPE_AT(ONE, 31)) MARK(BODY_AT(ONE, 31))
/* `r` comes with the variables of the body as they are there, and its lowest bit, the binder's own, goes to the key. */
#define BINDER_KEY(KIND, ONE)                                                                                                   \
    ONE("movq %q[d], %q[key]\n\t", FIRST_OF("a") "movq %q[a], %q[key]\n\t", FIRST_OF("a") "movq %q[a], %q[key]\n\t")            \
    "xorq %[" #KIND "_key], %q[key]\n\t"                                                                                        \
    "imulq %[key_by], %q[key], %q[key]\n\t"                                                                                     \
    "movl %k[r], %k[at]\n\t"                                                                                                    \
    "andl $1, %k[at]\n\t"                                                                                                       \
    ONE(FIRST_OF("f") "xorq %q[f], %q[at]\n\t", "xorq %q[d], %q[at]\n\t", FIRST_OF("f") "xorq %q[f], %q[at]\n\t")               \
    "leaq %c[key_from](%q[key],%q[at]), %q[key]\n\t"                                                                            \
    "shrq %q[r]\n\t"
/* For BEHIND: `l` has the variables of the other binder's body, and in its lowest bit it has to have what the new one's has. */
#define SAME_OWN(ID)                                                                                                            \
    "movl " NEW_1(20) ", %k[r]\n\t"                                                                                             \
    "movq " OF("r", 0) ", %q[r]\n\t"                                                                                            \
    "xorl %k[l], %k[r]\n\t"                                                                                                     \
    "testb $1, %b[r]\n\t"                                                                                                       \
    "jne .Lnone_" ID "%=\n\t"                                                                                                   \
    "shrq %q[l]\n\t"
#define LOOK_ON_BINDER(ID, KIND, TYPE, BODY, AFTER)                                                                             \
    LOOK_ON(ID, NEW_1, TYPE, BODY, BEHIND(ID, NEW_1, KIND, TYPE, BODY, 48, 52, "0", "8", "", SAME_OWN(ID)),                     \
            BEHIND(ID, NEW_1, KIND, BODY, TYPE, 52, 48, "8", "0", SAME_OWN(ID), ""), "1", AFTER)
#define BINDER_PIECE(KIND, S, ONE, AFTER)                                                                                       \
    ".L" #KIND "_" #S "_" #ONE "%=:\n\t"                                                                                        \
    BINDER_NODE(KIND, ONE)                                                                                                      \
    LOOK(#KIND "_" #S "_" #ONE, NEW_1, TYPE_AT(ONE, 0), BODY_AT(ONE, 0), BINDER_KEY(KIND, ONE)) ONE_ON(AFTER, copy)             \
    LOOK_ON_BINDER(#KIND "_" #S "_" #ONE, KIND, ONE("d", "a", "a"), ONE("f", "d", "f"), ONE_ON(AFTER, new))
#define BINDERS(KIND, AFTER, NINE)                                                                                              \
    BINDER_LINE(KIND, new, NINE)                                                                                                \
    ".L" #KIND "_new_IN_FN%=:\n\t" BINDER_NODE(KIND, IN_FN) ONE_ON(AFTER, new)                                                  \
    ".L" #KIND "_new_IN_ARG%=:\n\t" BINDER_NODE(KIND, IN_ARG) ONE_ON(AFTER, new)                                                \
    BINDER_LINE(KIND, copy, NINE)                                                                                               \
    BINDER_PIECE(KIND, copy, IN_FN, AFTER) BINDER_PIECE(KIND, copy, IN_ARG, AFTER) BINDER_PIECE(KIND, any, IN_NONE, AFTER)      \
    ".Lno_" #KIND "%=:\n\t"                                                                                                     \
    BACK("j", #KIND "_rests", "rest_next") BACK("i", #KIND "_heads", "head_next")                                               \
    "jmp .Lother%=\n"
/* What NINE is: with 9 digits the value of the ninth is still to be added. */
#define NO_NINES(ADD) ""
#define ADD_NINES(ADD) ADD
#define APP_NINES "vpaddd %c[shapes]+64(,%q[i],8), %g[w], %g[w]\n\tvpaddd %c[shapes]+128(,%q[j],8), %g[w], %g[w]\n\t"
#define BINDER_NINES(KIND) "vpaddd %c[" KIND "_heads]+128(,%q[i],8), %g[w], %g[w]\n\tvpaddd %c[" KIND "_rests]+64(,%q[j],8), %g[w], %g[w]\n\t"
#define READ_LINES(NINE)                                                                                                        \
        __asm__(LINES_ASM(NINE)                                                                                                 \
            : [before] "+&r"(before), [p] "+&r"(p), [due] "+&v"(due), [x] "=&x"(x), [y] "=&x"(y), [w] "=&x"(w), [i] "=&r"(i), [j] "=&r"(j), \
              [f] "=&r"(f), [a] "=&r"(a), [d] "=&r"(d), [l] "=&r"(l), [r] "=&r"(r), [key] "=&r"(key), [at] "=&r"(at),           \
              [bad] "=&Yk"(bad), [late] "=&Yk"(late), [linked] "+m"(linked)                                                     \
            : [xs] "r"(t.xs), [copies] "r"(t.copies), [beyond] "r"(t.beyond), [shapes] "i"(app_shape), [skip] "i"(APP_NEXT),    \
              [lam_heads] "i"(head_shape[0]), [lam_rests] "i"(rest_shape[0]), [all_heads] "i"(head_shape[1]), [all_rests] "i"(rest_shape[1]), \
              [head_text] "i"(HEAD_TEXT), [care] "i"(HEAD_CARE), [head_next] "i"(HEAD_NEXT), [rest_next] "i"(REST_NEXT),        \
              [app_begins] "i"(APP_BEGINS), [lam_begins] "i"(LAM_BEGINS), [all_begins] "i"(ALL_BEGINS),                         \
              [bits] "m"(K.app_bits), [text] "m"(K.app_text), [span] "m"(K.app_span), [words] "m"(K.app_words), [two_lines] "m"(K.two_lines), [stop] "m"(stop), \
              [lam_head_bits] "m"(K.head_bits[0]), [lam_rest_bits] "m"(K.rest_bits[0]), [lam_text] "m"(K.bind_text[0]), [bind_span] "m"(K.bind_span), \
              [all_head_bits] "m"(K.head_bits[1]), [all_rest_bits] "m"(K.rest_bits[1]), [all_text] "m"(K.bind_text[1]),         \
              [nines] "v"(nines), [zeros] "v"(zeros), [low] "v"(low), [both] "v"(both), [tens] "v"(tens), [hundreds] "v"(hundreds), [myriads] "v"(myriads), \
              [from_part] "v"(from_part), [from_body] "v"(from_body), [shifts] "v"(shifts), [bind_places] "v"(bind_places),     \
              [new_places] "v"(new_places), [used_places] "v"(used_places), [one_line] "v"(one_line),                           \
              [seen] "Yk"(seen), [upper] "Yk"(upper), [ids] "Yk"(ids), [first_upper] "Yk"(first_upper), [first_ids] "Yk"(first_ids), \
              [key_by] "i"(KEY_BY), [key_from] "i"(KEY_FROM), [lam_key] "i"(KIND_LAM), [all_key] "i"(KIND_ALL), [app] "i"(APP), [lam] "i"(LAM), [all] "i"(FORALL), [id_step] "i"(ID_STEP), \
              [OTHER] "i"(OTHER), [ODD_APPS] "i"(ODD_APPS), [ODD_APP] "i"(ODD_APP), [ODD_BINDER] "i"(ODD_BINDER)                \
            : "memory")
#endif

/* The number of each group in the upper half of its word. A name stays a number, the others become ids. */
INLINE __m512i numbers(__m512i x, __m512i tens, __m512i hundreds, __m512i myriads) {
    __m512i y = _mm512_madd_epi16(_mm512_maddubs_epi16(x, tens), hundreds);
    __asm__("vpmullq %1, %0, %0" : "+v"(y) : "v"(myriads)); /* Clang would clear another register for it first */
    return y;
}

#define SHAPE_AT(shapes, p, compare, with, bits) ((const void *)((const u8 *)(shapes) + _pext_u64(_cvtmask64_u64(compare(p, with, seen)), bits) * 8))

/* Makes the constant whose line is at `p`, and returns the next line. 0 if that is for const_line. */
INLINE const u8 *short_const(Out *o, Tables t, u64 before, const u8 *p, __m512i due, __m512i low, __m512i zeros, __m512i tens, const int nine) {
    if (load8(p) != load8(CONST_TEXT)) return 0;
    u64 below = _cvtmask64_u64(_mm512_cmplt_epu8_mask(_mm512_loadu_si512(p + 17), zeros));
    const u64 n = _tzcnt_u64(below); /* digits of N. For 0 and above MAX_NAME_DIGITS const_name has nothing that fits */
    below >>= n & 63;
    const __m512i *rest = &const_shape[_pext_u64(below, CONST_BITS)];
    const u8 *q = p + 17 + n;
    const __m512i x = _mm512_sub_epi8(picked_too(picked(low, const_name[n], p + 8), *rest, q), K.const_text);
    __m512i w = _mm512_mullo_epi64(_mm512_madd_epi16(_mm512_maddubs_epi16(x, tens), K.const_hundreds), K.const_myriads);
    if (nine) w = _mm512_add_epi32(w, K.const_nine);
    const __m128i us = _mm512_castsi512_si128(w);
    const __mmask8 unknown = _mm_mask_cmpge_epu32_mask((1 << MOST_US) - 1, us, _mm_set1_epi32((int)o->levels_known));
    const __mmask64 bad = _kor_mask64(_mm512_cmpgt_epu8_mask(x, K.const_span), unknown);
    if (any_of(bad, _mm512_cmpgt_epu32_mask(_mm512_sub_epi32(due, w), K.const_bound)) || o->us_cap - o->us_len < MAX_US) return 0;
    /* One that is not there is 0, and level 0 is always the one without a parameter. */
    const Level *l = o->levels;
    const u32 any = l[(u32)_mm_cvtsi128_si32(us)].has_param | l[(u32)_mm_extract_epi32(us, 1)].has_param | l[(u32)_mm_extract_epi32(us, 2)].has_param;
    _mm_storeu_si128((void *)(o->us + o->us_len), us);
    const Const c = {(u32)_mm_extract_epi32(_mm512_extracti32x4_epi32(w, NAME / 2), DWORD(NAME) % 4), (u32)o->us_len, ((const u8 *)rest)[CONST_COUNT], any * HAS_PARAM_UNIV};
    const_node(o, t, before, &c);
    return q + ((const u8 *)rest)[CONST_NEXT];
}

#ifndef APP_PAIRS
/* A binder, in read_most. */
#define BINDER(ALL)                                                                                                             \
    {                                                                                                                           \
        const HeadShape *h = SHAPE_AT(head_shape[ALL], p + 4, below_zero_at, zeros, K.head_bits[ALL]);                          \
        __mmask64 bad = _mm512_mask_cmpneq_epi8_mask(h->care, h->text, _mm512_loadu_si512(p + 4));                              \
        __m512i x = picked(low, h->pick, p + 4);                                                                                \
        p = moved(p, &h->next); /* and back if this is no such line */                                                          \
        const RestShape *r = SHAPE_AT(rest_shape[ALL], p, above_nine_at, nines, K.rest_bits[ALL]);                              \
        x = _mm512_sub_epi8(picked_too(x, r->pick, p), K.bind_text[ALL]);                                                       \
        p = moved(p, &r->next);                                                                                                 \
        __m512i w = numbers(x, tens, hundreds, myriads);                                                                        \
        if (nine) w = _mm512_add_epi32(_mm512_add_epi32(w, h->nine), r->nine);                                                  \
        bad = _kor_mask64(bad, _mm512_cmpgt_epu8_mask(x, K.bind_span));                                                         \
        if (unlikely(any_of(bad, _mm512_mask_cmpgt_epu32_mask(UPPER, w, due)))) { p -= h->next + r->next; goto more; }                 \
        const u32 type = (u32)_mm_extract_epi32(_mm512_castsi512_si128(w), DWORD(ARG));                                         \
        const u32 body = (u32)_mm_extract_epi32(_mm512_extracti32x4_epi32(w, FN / 2), DWORD(FN) % 4);                           \
        const __m512i n = _mm512_permutex2var_epi32(w, bind_places, _mm512_loadu_si512(&h->care));                              \
        due = _mm512_add_epi32(due, one_line);                                                                                  \
        binder_node(o, t, before, ALL, type, body, _mm512_castsi512_si256(n), from_part, shifts, from_body);                    \
        before += ID_STEP;                                                                                                      \
    }
#endif

INLINE const u8 *read_most(Out *o, const u8 *p, const u8 *most, NextLine *st, const int nine) {
    (void)st;
    const Tables t = o->t;
    u64 before = o->before, stop; /* after line `stop` something has to be looked at */
    const __m512i nines = _mm512_set1_epi8('9'), zeros = _mm512_set1_epi8('0'), low = kept16(K.low), tens = kept16(K.tens), hundreds = kept16(K.hundreds), myriads = kept16(K.myriads);
    const __mmask64 seen = kept(~ZERO_BITS);
    const __m256i from_part = kept8(_mm256_setr_epi32(-1, -1, 0, 0, 0, 0, 0, (HAS_FVAR | HAS_PARAM_UNIV) << 8));
    const __m512i one_line = kept16(K.one_line), new_places = kept16(K.new_places), bind_places = kept16(K.bind_places);
    /* For binder_node. A body has the variable of the binder in its lowest bit, which comes to the highest and is left out. */
    const __m256i shifts = kept8(_mm256_setr_epi64x(0x3931292119110901, 0x3830282018100800, 0x3830282018100800, 0x3830282018100800));
    const __m256i from_body = kept8(_mm256_setr_epi32(-1, 0x7fffffff, 0, 0, 0, 0, 0, (HAS_FVAR | HAS_PARAM_UNIV) << 8));
    const u8 *const near = most - 1000 * 256; /* up to here a thousand lines with an expression can be read, and `stop` is never after more */
    __m512i due;
#ifdef APP_PAIRS
    const __m512i both = kept16(K.both), used_places = kept16(K.used_places);
    const __mmask16 upper = (__mmask16)kept(UPPER), first_upper = (__mmask16)kept(1 << DWORD(ARG) | 1 << DWORD(FN) | 1 << DWORD(OWN));
    const __mmask8 ids = (__mmask8)kept(0x3f), first_ids = (__mmask8)kept(1 << ARG | 1 << FN | 1 << OWN);
#endif

count: /* No line with an expression has 256 bytes, so the one after so many is the first one that can begin behind `most`. The other lines
          are not counted: after one that ends behind `near` this is worked out again. */
    stop = before + least_of(o->full - before, (((u64)(most - p) >> 8) + 1) * ID_STEP);
stop_there:
    due = _mm512_add_epi32(K.more_due, _mm512_maskz_set1_epi32(0x0aaa, (int)before));
    due = _mm512_mask_set1_epi32(due, (__mmask16)(1 << DWORD(LEFT)), (int)(stop - before) + 1); /* 1 more, so that it is never exactly that */
names_changed:
    due = _mm512_mask_set1_epi32(due, 1 << DWORD(NAME), (int)o->names - 1);
    due = _mm512_mask_set1_epi32(due, 1 << OWN_NAME, (int)o->names);
next:
#ifdef APP_PAIRS
    if (load4(p) == NAME_BEGINS) goto names;
    if (load4(p) != APP_BEGINS && load4(p) != LAM_BEGINS && load4(p) != ALL_BEGINS) goto more;
    {
        __m512i x, y, w;
        __mmask64 bad;
        __mmask16 late;
        u64 i, j, f, a, d, l, r, key;
        u32 at;
        if (nine) READ_LINES(ADD_NINES);
        else READ_LINES(NO_NINES);
        if (unlikely(at != OTHER)) {
            if (at == ODD_BINDER) {
                /* The flags are those of the parts as well, which it adds in any case. */
                const ExprNode *e = node_at(t, before) + 1;
                odd_node(o, (u32)before + ID_STEP, e->tag, e->flags, e->a, e->b, e->c);
            } else {
                if (at == ODD_APPS) {
                    app_again(o, t, before);
                    before += ID_STEP;
                }
                app_again(o, t, before);
            }
            before += ID_STEP;
            goto next;
        }
    }
    if (load4(p) == NAME_BEGINS) goto names;
    if (load4(p) != APP_BEGINS) goto more; /* also with a binder that has no template */
#else
    switch (load4(p)) {
    case APP_BEGINS: break;
    case LAM_BEGINS: BINDER(0) goto next;
    case ALL_BEGINS: BINDER(1) goto next;
    case NAME_BEGINS: goto names;
    default: goto more;
    }
#endif
    {
        const AppShape *s = SHAPE_AT(app_shape, p, above_nine_at, nines, K.app_bits);
        const __m512i x = _mm512_sub_epi8(picked(low, s->pick, p), K.app_text);
        __m512i w = numbers(x, tens, hundreds, myriads);
        if (nine) w = _mm512_add_epi32(w, s->nine);
        if (before == stop) goto look;
        if (any_of(_mm512_cmpgt_epu8_mask(x, K.app_span), _mm512_cmpgt_epu32_mask(_mm512_sub_epi32(due, w), K.app_bound))) goto out;
        p += s->next;
        const u32 a = (u32)_mm_extract_epi32(_mm512_castsi512_si128(w), DWORD(ARG));
        const __m256i n = _mm512_castsi512_si256(_mm512_permutex2var_epi32(w, new_places, K.app_words));
        app_node(o, t, before, (u32)_mm_extract_epi32(_mm256_castsi256_si128(n), 3), a, n, from_part);
        before += ID_STEP;
        due = _mm512_add_epi32(due, one_line);
        goto next;
    }
names:
    if (unlikely(before == stop)) goto look;
name:
    if (unlikely(p > near) && p > most) goto out;
    {
        const __m512i *pick = SHAPE_AT(name_shape, p + 4, above_nine_at, nines, K.name_bits);
        __m512i x = _mm512_sub_epi8(picked(low, *pick, p + 4), K.name_text);
        const __mmask64 bad = _mm512_cmpgt_epu8_mask(x, K.name_span);
        x = _mm512_mullo_epi64(_mm512_madd_epi16(_mm512_maddubs_epi16(x, K.name_tens), K.name_hundreds), K.name_myriads);
        const __m512i own = _mm512_castps_si512(_mm512_movehdup_ps(_mm512_castsi512_ps(x)));
        if (unlikely(any_of(bad, _mm512_cmpgt_epu32_mask(_mm512_sub_epi32(due, own), K.name_bound)))) goto more;
        const u32 pre = (u32)_mm_extract_epi32(_mm512_extracti32x4_epi32(x, NAME_PRE / 2), DWORD(NAME_PRE) % 4);
        const u8 *q = p + ((const u8 *)pick)[NAME_NEXT];
        if (((const u8 *)pick - (const u8 *)name_shape) & IS_STR) {
            q = short_name(o, q, pre);
            if (!q) goto more;
        } else {
            const u64 num = (u64)_mm_extract_epi64(_mm512_castsi512_si128(x), NAME_NUM + 1) + (u32)_mm_extract_epi32(_mm512_castsi512_si128(x), DWORD(NAME_NUM));
            const u32 hash = num_name_hash(pre, num);
            if (likely(num < NAME_SMALL) ? !add_name(o, pre, (u32)num << 2 | 2, hash) : !add_big(o, pre, num, hash)) goto more;
        }
        p = q;
        due = _mm512_add_epi32(due, K.one_name);
        if (load4(p) == NAME_BEGINS) goto name;
        if (likely(p <= near)) goto next;
        if (p > most) goto out;
        goto count;
    }
more:
    if (unlikely(before == stop)) goto look;
    if (p[2] == 'c') {
        const u8 *q = short_const(o, t, before, p, due, low, zeros, tens, nine);
        if (!q && !(q = long_const(o, p, before))) goto out;
        p = q;
    } else if (p[2] == 'f' || (p[2] == 'i' && p[3] == 'e')) {
        const u8 *const kind = p + 8 + shapes_width; /* in `,"lam"`, `,"letE"` or `,"proj"` */
        const int binder = p[2] == 'f' || kind[1] == 'a';
        if (!binder && p > most) goto out;
        const u8 *q = binder ? binder_line(o, p, before) : *kind == 'p' ? proj_line(o, p, before) : let_line(o, p, before);
        if (!q) goto out;
        p = q;
        if (!binder && p > most) { before += ID_STEP; goto out; }
    } else {
        const u8 *q;
        if (p > most || !(q = other_line(o, p, before))) goto out;
        p = q;
        if (p > most) goto out;
        if (p > near) goto count;
        goto names_changed;
    }
    before += ID_STEP;
    due = _mm512_add_epi32(due, one_line);
    goto next;
look:
    if (p > most) { /* on to the last line of ten, as the others look for that only there */
        const u64 left = 9 - before / ID_STEP % 10;
        if (left == 0) goto out;
        stop = before + left * ID_STEP;
        goto stop_there;
    }
    if (before != o->full || more_lines(o)) goto count;
out:
    o->before = before;
    return p;
}
#endif

/* ------------------------------------------------------------------ reading with AVX2 */
#if READER == AVX2

/* The numbers of a line are in windows of 32 bytes. Each is less a template and then not above its span,
   and VPSHUFB brings the digits to their places in either half. The rest is compared as it is. For an
   application that is one window, with the end of the line and the 14 bytes that begin another
   application, so those are known when that is read. Its other window begins at `"arg":`, 5 bytes before A, and has 4 bytes in the
   middle of it twice, in either half: so for up to 8 digits all of A is in the lower half and all of F in the upper one. Lines
   with ids of 9 digits don't fit, so theirs begins 8 bytes before A and has no byte twice.

   ABOVE is added to all text first, so that what is above '9' has its top bit, and the templates have it too. */
#define ABOVE 0x46
typedef struct { __m128i lead; u64 next, unused; } Rest;
typedef struct { __m256i low, span, pick; Rest rest; } Shape;
typedef struct { __m256i first, text; u64 skip; u32 word, unused[5]; } Head; /* the first 32 bytes and the last */
_Static_assert(sizeof(Shape) == 128 && sizeof(Head) == 96, "templates");

/* The last: what to add to the ids, the last word of the node, which is less than 0 there, and in words 4 and 5 how far the next line is. */
static __m256i app_low[1 << 10], app_span[1 << 10], app_pick[1 << 10], app_rest[1 << 10];
static Shape bn_shape[1 << 11], type_shape[2][33]; /* the latter by where the first byte above '9' is, from byte 16 on */
static Head heads[2][5];
static const Head *head_of[2][256];
static struct { __m256i tail_care, tail_own, lam, lam_id, ten, hundred, tens, hundreds, pack, myriads, app_hundreds, app_myriads, step, two_steps, above_type; u64 lam_info, width; u32 app_bits, bn_bits; } K;

/* The digits [from, from + n) of a window go to the 8 bytes at `group` of their half, aligned right. A first
   digit of several is not 0 and is counted from 1. */
static void number_to(u8 *low, u8 *span, u8 *pick, u32 *lead, u32 step, u32 from, u32 n, u32 group) {
    for (u32 i = 0; i < n; i++) {
        u32 p = from + i;
        int first = i == 0 && n > 1;
        low[p] = first ? '1' : '0';
        span[p] = !first ? 9 : n == 9 ? 0 : 8;
        if (i + 8 >= n) pick[(p & 16) + group + 8 + i - n] = (u8)(p & 15);
    }
    if (n > 1) *lead = (u32)ten_to(n - 1) * step;
}
static void text_to(u8 *low, u8 *span, u32 at, const char *s) {
    for (; *s && at < 32; s++, at++) { low[at] = (u8)*s; span[at] = 0; }
}
static __m256i with_above(const u8 *low, u32 from) {
    u8 x[32];
    for (u32 i = 0; i < 32; i++) x[i] = (u8)(low[i] + (i < from ? 0 : ABOVE));
    return _mm256_loadu_si256((void *)x);
}
static void blank(u8 *low, u8 *span, u8 *pick) {
    memset(low, 0, 32);
    memset(span, 255, 32);
    memset(pick, 128, 32);
}
static void fill_app(u32 at, u32 a, u32 f) {
    u8 low[32], span[32], pick[32];
    u32 lead[8] = {[0] = WORD(APP, 0), [4] = 29 + a + f + shapes_width};
    const int twice = shapes_width < 9;
    Text t = {0};
    put(&t, APP_TEXT + (twice ? 5 : 6)); digits(&t, a); put(&t, FN_TEXT); digits(&t, f);
    put(&t, IE_TEXT); digits(&t, shapes_width); put(&t, END_TEXT);
    blank(low, span, pick);
    for (u32 i = 0; i < 32; i++) {
        u32 k = twice && i >= 4 && i < 16 ? i + 4 : i;
        if (k < t.n) low[i] = (u8)t.s[k], span[i] = t.s[k] == '0' ? 9 : 0;
    }
    number_to(low, span, pick, &lead[3], ID_STEP, twice ? 5 : 8, a, 8);
    number_to(low, span, pick, &lead[6], ID_STEP, (twice ? 15 : 14) + a, f, 0);
    app_low[at] = with_above(low, 0);
    app_span[at] = _mm256_loadu_si256((void *)span);
    app_pick[at] = _mm256_loadu_si256((void *)pick);
    app_rest[at] = _mm256_loadu_si256((void *)lead);
}
static void put_shape(Shape *s, u32 from, const u8 *low, const u8 *span, const u8 *pick, const u32 *lead, u64 next) {
    *s = (Shape){with_above(low, from), _mm256_loadu_si256((const void *)span),
                 _mm256_loadu_si256((const void *)pick), {_mm_loadu_si128((const void *)lead), next, 0}};
}
static void fill_bn(u32 at, u32 b, u32 n) {
    u8 low[32], span[32], pick[32];
    u32 lead[4] = {0}; /* N, T, B, 0 */
    blank(low, span, pick);
    number_to(low, span, pick, &lead[2], ID_STEP, 0, b, 8);
    text_to(low, span, b, NAME_TEXT);
    number_to(low, span, pick, &lead[0], 1, b + 8, n, 0);
    text_to(low, span, b + 8 + n, TYPE_TEXT); /* 9 + 8 + 7 + 8 bytes at most */
    put_shape(&bn_shape[at], 0, low, span, pick, lead, b + n + 16);
}

static int prepare(u32 width, u32 high) {
    shapes_width = width;
    shapes_high = high;
    /* A place that no line has: 0 is the only byte that fits, and there is one that is not. */
    memset(app_low, ABOVE, sizeof app_low);
    memset(app_span, 0, sizeof app_span);
    memset(app_rest, 0, sizeof app_rest);
    memset(bn_shape, 0, sizeof bn_shape);
    for (u32 i = 0; i < sizeof bn_shape / sizeof *bn_shape; i++) bn_shape[i].low = _mm256_set1_epi8(ABOVE);
    memset(type_shape, 0, sizeof type_shape);
    if (!app_places(width, width == 9 ? 6 : 5, 32) || !bn_places(width, 32)) { shapes_width = 0; return 0; }
    for (u32 all = 0; all < 2; all++) {
        for (u32 n = 1; n <= width; n++) {
            u8 low[32], span[32], pick[32];
            u32 lead[4] = {0};
            blank(low, span, pick);
            number_to(low, span, pick, &lead[1], ID_STEP, 16, n, 8);
            text_to(low, span, 16 + n, all ? "}" : "}}\n");
            put_shape(&type_shape[all][16 + n], 16, low, span, pick, lead, all ? n + 9 + width : n + 3);
        }
        heads[all][4] = (Head){.text = _mm256_setzero_si256(), .skip = 32}; /* the line has no 0 there */
        for (u32 i = 0; i < 256; i++) head_of[all][i] = &heads[all][4];
        for (u32 i = 0; i < 4; i++) {
            Text t = {0};
            put(&t, all ? ALL_TEXT : LAM_TEXT_2);
            put(&t, INFO[i]);
            put(&t, "\",\"body\":"); /* 42 to 49 bytes, or 45 to 52 without the beginning of a lambda, which K.lam has */
            heads[all][i] = (Head){.first = _mm256_loadu_si256((void *)t.s), .text = _mm256_loadu_si256((void *)(t.s + t.n - 32)), .skip = t.n + (all ? 0 : 6 + width),
                                   .word = WORD(all ? FORALL : LAM, i)};
            head_of[all][(u8)INFO[i][1]] = &heads[all][i];
        }
    }
    /* The id ends at byte 16 of `tail`, and is moved to the start of a lambda from there. */
    u8 care[32] = {0}, pick[32];
    memset(care + 9 - width, 255, 23 + width);
    K.tail_care = _mm256_loadu_si256((void *)care);
    memset(care + 18, 0, 14);
    K.tail_own = _mm256_loadu_si256((void *)care);
    /* What more there is to count after the last line of ten and of a hundred. */
    memset(care, 0, 32);
    care[14] = 1, care[15] = 246;
    K.ten = _mm256_loadu_si256((void *)care);
    care[13] = 1, care[14] = 246, care[15] = 0;
    K.hundred = _mm256_loadu_si256((void *)care);
    const char z = (char)128;
    K.hundreds = _mm256_setr_epi64x(0x0001006400010064, 0x000200c8000200c8, 0x0001006400010064, 0x000200c8000200c8);
    K.pack = _mm256_setr_epi8(0, 1, 4, 5, z, z, z, z, 8, 9, 12, 13, z, z, z, z,
                              0, 1, 4, 5, 8, 9, 12, 13, z, z, z, z, z, z, z, z);
    K.myriads = _mm256_setr_epi32(1 << 16 | 10000, 0, 2 << 16 | 20000, 0, 1 << 16 | 10000, 2 << 16 | 20000, 0, 0);
    K.lam_info = sizeof LAM_TEXT + sizeof LAM_TEXT_2 - 1 + width;
    K.width = width;
    K.tens = _mm256_set1_epi16(0x010a);
    K.step = _mm256_setr_epi32(0, ID_STEP, ID_STEP, ID_STEP, ID_STEP, ID_STEP, ID_STEP, ID_STEP);
    K.two_steps = _mm256_add_epi32(K.step, K.step);
    K.above_type = _mm256_setr_epi64x(0, 0, 0x4646464646464646, 0x4646464646464646);
    K.app_hundreds = _mm256_set1_epi32(2 << 16 | 200);
    K.app_myriads = _mm256_set1_epi32(2 << 16 | 20000);
    K.app_bits = (u32)(APP_BITS | APP_ZEROS);
    K.bn_bits = (u32)BN_BITS;
    memset(pick, 128, 32);
    Text t = {0};
    put(&t, LAM_TEXT);
    for (u32 i = 0; i < width; i++) pick[t.n++] = (u8)(16 - width + i);
    put(&t, LAM_TEXT_2); /* 33 bytes at least */
    K.lam = _mm256_loadu_si256((void *)t.s);
    K.lam_id = _mm256_loadu_si256((void *)pick);
    __asm__("" : : "r"(&K) : "memory"); /* or Clang tests each time whether this ran */
    return 1;
}

INLINE __m256i load32(const u8 *p) { return _mm256_loadu_si256((const void *)p); }
INLINE __m256i kept32(__m256i x) { __asm__("" : "+x"(x)); return x; } /* so Clang does not look for another way to say it */

#define COUNT_DUE WITH_MEMORY(due, _mm256_add_epi32, "vpaddd", due, &K.step, __m256i)
INLINE const u8 *read_most(Out *o, const u8 *p, const u8 *most, NextLine *st, const int nine) {
    const Tables t = o->t;
    u64 before = o->before, stop = o->stop, hundred = o->hundred;
    const __m256i one = _mm256_setr_epi32(0, 0, 0, 1 << 24, 0, 0, 0, 0), care = K.tail_care, above = _mm256_set1_epi8(ABOVE);
    const __m256i from_part = _mm256_setr_epi32(-1, -1, 0, 0, 0, 0, 0, (HAS_FVAR | HAS_PARAM_UNIV) << 8), all_ones = kept32(_mm256_set1_epi32(-1)), zero = kept32(_mm256_setzero_si256());
    __m256i tail = load32(st->tail);
    /* What each number of a line has to be less than: how many names there are, and the line's own id. The last word is
       the id after that. Where a line has no number it is more than 0. */
    __m256i due = _mm256_add_epi32(_mm256_set1_epi32((int)before), _mm256_setr_epi32(0, 4, 4, 4, 4, 4, 4, 8));
    due = _mm256_blend_epi32(due, _mm256_castsi128_si256(_mm_cvtsi32_si128((int)(u32)o->names)), 1);
    _Static_assert(ID_STEP == 4, "due");

#define COUNT_ID(by) tail = _mm256_add_epi8(tail, by)
next_line:
    if (p[2] == 'f') goto all;
    if (p[2] != 'a') goto no_app;
first_app:
    if (!TEXT_IS(p, "{\"app\":{\"arg\":")) goto out;
    {
        /* For `n` of app_node: A is in word 3 and F in word 6, the next two ids in words 2 and 7, its last word in word 0, and word 1 is 0. */
        const __m256i even = _mm256_setr_epi32(1, 1, 1, 6, 3, 1, 2, 0);
        const __m256i odd = _mm256_setr_epi32(1, 1, 1, 6, 3, 1, 7, 0);
        const __m256i window = _mm256_setr_epi32(0, 2, 3, 4, 4, 5, 6, 7);
/* The application at `p`, the first or, with D, the second of two. */
#define APP_LINE(D, PLACES)                                                                                                     \
            __m256i v = _mm256_add_epi8(nine ? load32(p + 6) : _mm256_permutevar8x32_epi32(load32(p + 5), window), above);      \
            const u64 at = _pext_u32((u32)_mm256_movemask_epi8(v), K.app_bits);                                                 \
            __m256i x = _mm256_sub_epi8(v, _mm256_loadu_si256(AT(app_low)));                                                    \
            __m256i bad = _mm256_subs_epu8(x, _mm256_loadu_si256(AT(app_span)));                                                \
            __m256i ids = _mm256_shuffle_epi8(x, _mm256_loadu_si256(AT(app_pick)));                                             \
            if (nine) ids = _mm256_or_si256(ids, _mm256_permute4x64_epi64(ids, 0x4e)); /* A and F may be in either half */      \
            ids = _mm256_madd_epi16(_mm256_maddubs_epi16(ids, K.tens), K.app_hundreds);                                         \
            ids = _mm256_madd_epi16(_mm256_packus_epi32(zero, ids), K.app_myriads);                                             \
            WITH_MEMORY(ids, _mm256_add_epi32, "vpaddd", ids, AT(app_rest), __m256i);                                           \
            p = moved(p, NEXT);                                                                                                 \
            const __m256i off = _mm256_xor_si256(load32(p - 18), tail);                                                         \
            /* Numbers less than the line's own id, which for the second of two is the id after `due`. */                       \
            if (D) bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(ids, due));                                                    \
            else bad = _mm256_blendv_epi8(all_ones, bad, kept32(_mm256_cmpgt_epi32(due, ids)));                                 \
            const __m256i n = kept32(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(ids, due, 0x84), PLACES));                  \
            if (unlikely(!_mm256_testz_si256(_mm256_or_si256(bad, off), care))) {                                               \
                /* Is it only that no application follows? Before `care` begins there are 4 bytes at most, and in those `bad`   \
                   has text that is known to be right. */                                                                       \
                if (!_mm256_testz_si256(_mm256_or_si256(bad, _mm256_and_si256(off, K.tail_own)), care)) { p -= *NEXT; goto out; } \
                app_node(o, t, before, (u32)_mm_extract_epi32(_mm256_castsi256_si128(n), 3),                                    \
                         (u32)_mm_extract_epi32(_mm256_castsi256_si128(ids), 3), n, from_part);                                 \
                if (D) COUNT_DUE;                                                                                               \
                break;                                                                                                          \
            }                                                                                                                   \
            app_node(o, t, before, (u32)_mm_extract_epi32(_mm256_castsi256_si128(n), 3),                                        \
                         (u32)_mm_extract_epi32(_mm256_castsi256_si128(ids), 3), n, from_part);                                 \
            before += ID_STEP;                                                                                                  \
            tail = _mm256_add_epi8(tail, one);
#define AT(table) ((const __m256i *)((const u8 *)table + at * 8)) /* a multiple of 32, see APP_ZEROS */
#define NEXT ((const u64 *)AT(app_rest) + 2)
        /* Two copies, for even ids and for odd ones, since no ten ends with an even one. */
        if (!(before & ID_STEP)) { due = _mm256_sub_epi32(due, K.step); goto odd; }
        for (;;) {
            { APP_LINE(0, even) }
odd:        { APP_LINE(ID_STEP, odd) }
            WITH_MEMORY(due, _mm256_add_epi32, "vpaddd", due, &K.two_steps, __m256i);
            if (unlikely(before == stop)) { NEXT_TEN } /* the next line is known to begin as an application does */
        }
#undef AT
#undef NEXT
        before += ID_STEP;
        tail = _mm256_add_epi8(tail, one);
        COUNT_DUE;
        if (unlikely(before == stop)) goto ten;
    }
    if (p[2] == 'f') goto all;
no_app:
    if (p[3] != 'e') goto more; /* `{"ie":`, or a `let` that goes out from there */
#define BINDER(ALL)                                                                                                             \
    {                                                                                                                           \
        /* The second letter of the binder info is another one for each. */                                                     \
        const Head *h = ALL ? head_of[1][p[sizeof ALL_TEXT]] : head_of[0][p[K.lam_info]];                                       \
        __m256i bad = ALL ? _mm256_xor_si256(load32(p), h->first)                                                               \
                          : _mm256_xor_si256(_mm256_or_si256(_mm256_shuffle_epi8(tail, K.lam_id), K.lam), load32(p));           \
        p = moved(p, &h->skip); /* and back if this is no such line */                                                          \
        bad = _mm256_or_si256(bad, _mm256_xor_si256(load32(p - 32), h->text));                                                  \
        __m256i v = _mm256_add_epi8(load32(p), above);                                                                          \
        const Shape *r = &bn_shape[_pext_u32((u32)_mm256_movemask_epi8(v), K.bn_bits)];                                         \
        __m256i x = _mm256_sub_epi8(v, r->low);                                                                                 \
        bad = _mm256_or_si256(bad, _mm256_subs_epu8(x, r->span));                                                               \
        p = moved(p, &r->rest.next);                                                                                            \
        /* T begins in the middle of its window. What is before it was compared, or `bad` has something. */                     \
        __m256i u = load32(p - 16);                                                                                             \
        WITH_MEMORY(u, _mm256_add_epi8, "vpaddb", u, &K.above_type, __m256i);                                                   \
        const Shape *s = &type_shape[ALL][_tzcnt_u32((u32)_mm256_movemask_epi8(u))];                                            \
        __m256i w = _mm256_sub_epi8(u, s->low);                                                                                 \
        bad = _mm256_or_si256(bad, _mm256_subs_epu8(w, s->span));                                                               \
        /* In the lower half digits of N and those of B, in the upper of N and T. */                                            \
        __m256i g = _mm256_or_si256(_mm256_shuffle_epi8(x, r->pick), _mm256_shuffle_epi8(w, s->pick));                          \
        g = _mm256_madd_epi16(_mm256_maddubs_epi16(g, K.tens), K.hundreds);                                                     \
        g = _mm256_madd_epi16(_mm256_shuffle_epi8(g, K.pack), K.myriads);                                                       \
        __m128i ids = _mm256_castsi256_si128(g), more = _mm256_extracti128_si256(g, 1);                                         \
        WITH_MEMORY(ids, _mm_add_epi32, "vpaddd", ids, &r->rest.lead, __m128i);                                                 \
        WITH_MEMORY(ids, _mm_add_epi32, "vpaddd", ids, &s->rest.lead, __m128i); /* N, T, B, 0 */                                \
        ids = _mm_add_epi32(ids, more);                                                                                         \
        bad = _mm256_blendv_epi8(all_ones, bad, kept32(_mm256_cmpgt_epi32(due, _mm256_zextsi128_si256(ids))));                  \
        p = moved(p, &s->rest.next);                                                                                            \
        if (ALL) bad = _mm256_or_si256(bad, _mm256_and_si256(_mm256_xor_si256(load32(p - 18), tail), K.tail_own));              \
        if (unlikely(!_mm256_testz_si256(bad, bad))) { p -= h->skip + r->rest.next + s->rest.next; goto out; }                  \
        _mm_storeu_si128((void *)&node_at(t, before)[1].a, ids);                                                                \
        binder_from_ids(o, t, before, ALL, h->word, (u32)_mm_cvtsi128_si32(ids), (u32)_mm_extract_epi32(ids, 1),                \
                    (u32)_mm_extract_epi32(ids, 2));                                                                            \
        before += ID_STEP;                                                                                                      \
        tail = _mm256_add_epi8(tail, one);                                                                                      \
        COUNT_DUE;                                                                                                              \
        if (unlikely(before == stop)) goto ten;                                                                                 \
    }
    BINDER(0)
    if (p[2] == 'a') goto first_app;
    if (p[2] != 'f') goto no_app;
all:
    BINDER(1)
    goto next_line;
more:
    if (p[2] == 'c') {
        Const e;
        const u8 *q = const_line(o, p, &e);
        if (!q) goto out;
        q += 10 + K.width;
        if (!_mm256_testz_si256(_mm256_xor_si256(load32(q - 18), tail), K.tail_own)) goto out; /* all but the `]` */
        const_node(o, t, before, &e);
        p = q;
        before += ID_STEP;
        tail = _mm256_add_epi8(tail, one);
        COUNT_DUE;
        if (unlikely(before == stop)) goto ten;
        goto next_line;
    }
    goto out;
ten:
    NEXT_TEN
    goto next_line;
out:
    o->before = before;
    o->stop = stop;
    o->hundred = hundred;
    _mm256_storeu_si256((void *)st->tail, tail);
    return p;
}
#endif

/* ------------------------------------------------------------------ reading byte by byte */
#if READER == SCALAR

static int prepare(u32 width, u32 high) {
    shapes_width = width;
    shapes_high = high;
    return 1;
}

INLINE const u8 *read_most(Out *o, const u8 *p, const u8 *most, NextLine *st, const int nine) {
    const Tables t = o->t;
    const u32 first = (u32)(o->before / ID_STEP) + 1;
    u32 id = first;
    (void)nine;
    for (; (id - 1) * ID_STEP < o->full; id++) {
        if (p > most && id % 10 == 0 && id != first) break; /* as the others do */
        const u8 *q = p;
        const u32 before = (id - 1) * ID_STEP;
        u32 a, b;
        if (q[2] == 'c') {
            Const e;
            if (!(q = const_line(o, q, &e)) || !text_is(&q, "]},\"ie\":") || number(&q) != id || !text_is(&q, END_TEXT)) break;
            const_node(o, t, before, &e);
        } else if (q[2] == 'a') {
            if (!text_is(&q, APP_TEXT) || !part(&q, id, &a) || !text_is(&q, FN_TEXT) || !part(&q, id, &b)
                || !text_is(&q, IE_TEXT) || number(&q) != id || !text_is(&q, END_TEXT)) break;
            app_node(o, t, before, b * ID_STEP, a * ID_STEP);
        } else if (q[2] == 'f' || (q[2] == 'i' && q[3] == 'e')) {
            if (!(q = binder_line(o, q, before))) break;
        } else break;
        p = q;
    }
    count_from(o, st, id);
    return p;
}
#endif

/* Clang keeps what the common lines need in registers only if nothing is called between them. So the
   other lines are out here. */
SLOW const u8 *read_short(Out *o, const u8 *p, const u8 *most, NextLine *st) { return read_most(o, p, most, st, 0); }
SLOW const u8 *read_nine(Out *o, const u8 *p, const u8 *most, NextLine *st) { return read_most(o, p, most, st, 1); }
INLINE const u8 *read_lines(Out *o, const u8 *p, const u8 *most, NextLine *st, const int nine) {
#if READER == AVX512 /* which has the other lines where these are */
    return nine ? read_nine(o, p, most, st) : read_short(o, p, most, st);
#else
    do {
        if (unlikely(o->before == o->full)) { /* the last line of a thousand: st->tail has to be written again */
            if (!more_lines(o)) break;
            count_from(o, st, o->before / ID_STEP + 1);
        }
        p = nine ? read_nine(o, p, most, st) : read_short(o, p, most, st);
        if (p > most) break;
        if (unlikely(o->before == o->full)) continue;
        const u8 *q;
        if (p[2] == 'i' && p[3] == 'e') {
            /* After the digits, `,"proj"` or `,"letE"`. */
            if (!(q = p[8 + shapes_width] == 'p' ? proj_line(o, p, o->before) : let_line(o, p, o->before))) break;
            /* Counts that line. After the last one of a thousand it is done above. */
            o->before += ID_STEP;
            if (st->tail[15]++ == '9' && o->before != o->full) count_from(o, st, o->before / ID_STEP + 1);
        } else if ((q = other_lines(o, p, most, o->before)) == p) break;
        p = q;
    } while (p <= most);
    return p;
#endif
}

/* ------------------------------------------------------------------ the call */

/* No line with an expression is looked at further than this from its start. Another one may be longer than
   that, but not than 11 of these, and after it a reader looks where it is. */
#define TEXT_READ 160

/* The templates above are for one width of ids at a time and at fixed addresses, which the loops have in their
   instructions. So whoever reads owns them, and says so here. Another thread that calls in the meantime is told
   that nothing was read, and goes on with the readers of parser.blood, which have nothing in common. */
static u32 taken;
typedef struct { void *at; u64 len; } Slice; /* as Blood passes one that may be changed */
/* Reads lines from st->at on, up to id run->limit, and completes them. Returns whether it read any. As next_ids
   in parser.blood has it, st->end is no more than the next multiple of 1000: st->tail is not counted any
   further, but written again for the next thousand. */
INLINE u8 read_owned(const u8 *text, u64 len, const Slice *xs, const Slice *copies, Vec *odd, const Slice *longs, Vec *names, Vec *strs, Vec *nums,
                     Vec *us, Vec *decls, Vec *lparams, Vec *decl_names, Vec *by_name, NameSet *set, NextName *name,
                     const Level *levels, u64 levels_len, u64 levels_known, NextLine *st, FastRun *run) {
    u32 width = (u32)run->width;
    u64 at = st->at + 18;
    if (width < 5 || width > 9 || st->id >= st->end || st->end > run->limit || run->limit > xs->len || run->limit > COPY_IDS || st->end - st->id > odd->cap - odd->len) return 0;
    if (st->end % 100 || run->limit % 100) return 0; /* only looked at after the last line of ten, or of a hundred */
    if (copies->len < 16 || copies->len & (copies->len - 1)) return 0;
    const u32 high = st->id >= HIGH_IDS;
    if ((shapes_width != width || shapes_high != high) && !prepare(width, high)) return 0;
    if (run->names != names->len || run->names == 0 || run->names >= 1u << 30 || us->len >= 1u << 31 || levels_known >= 1u << 31) return 0;
    if (set->slots.len & (set->slots.len - 1) || set->count > set->slots.len / 2 || strs->len >= 1u << 30 || decls->len >= 1u << 30 || decl_names->len >= 1u << 30) return 0;
    const u64 last = len - 11 * TEXT_READ; /* so ten lines can be read without looking again */
    const u64 room = least_of(least_of(names->cap, 1u << 30) - names->len, least_of(least_of(strs->cap, 1u << 30) - strs->len - (strs->len < strs->cap), set->slots.len / 2 - set->count));
    Out out = {
        .t = {xs->at, copies->at, ~(copies->len / 2 - 4)}, .odd = odd->at, .odd_count = odd->len, .odd_len = odd->cap, .longs = longs->at, .longs_len = longs->len, .text = text, .limit = least_of(run->limit, high ? COPY_IDS : least_of(ten_to(width), HIGH_IDS)),
        .before = (st->id - 1) * ID_STEP, .stop = (st->ten - 1) * ID_STEP, .hundred = (st->hundred - 1) * ID_STEP, .full = (st->end - 1) * ID_STEP,
        .names = names->len, .names_full = names->len + room,
        .slots = set->slots.at, .mask = set->slots.len - 1, .name_at = names->at, .str_at = strs->at, .nums = nums, .lparams = lparams, .by_name = by_name,
        .levels = levels, .us = us->at, .decl_names = decl_names->at, .decls = decls->at, .us_len = us->len, .us_cap = us->cap,
        .levels_known = least_of(levels_known, levels_len), .decls_len = (u32)decls->len, .names_len = (u32)decl_names->len, .strs_len = (u32)strs->len,
        .decls_full = decls->len + least_of(least_of(decls->cap, 1u << 30) - decls->len, least_of(decl_names->cap, 1u << 30) - decl_names->len),
        .roots = run->last_root, .all_roots = run->all_roots != 0, .block_order = run->block_order,
    }, *o = &out;
    linked = run->linked;
#if READER == AVX512
    if (name->id != names->len) out.names_full = names->len; /* none is read then */
    out.names_full = least_of(out.names_full, ten_to((u32)name->width));
    if (names_width != name->width) prepare_names((u32)name->width);
#else
    out.due = name->id == names->len ? *name : NO_NAME;
    put_due(o);
#endif
    const u8 *p = width == 9 ? read_lines(o, text + at, text + last, st, 1) : read_lines(o, text + at, text + last, st, 0);
    if (p == text + at) return 0;
#if READER == AVX512
    count_from(o, st, out.before / ID_STEP + 1);
#endif
    st->at = (u64)(p - text) - 18;
    st->id = out.before / ID_STEP + 1;
    st->ten = out.stop / ID_STEP + 1;
    st->hundred = out.hundred / ID_STEP + 1;
    st->end = out.full / ID_STEP + 1;
    run->longs = out.longs_count;
    run->linked = linked;
    odd->len = out.odd_count;
    set->count += out.names - names->len;
#if READER == AVX512
    if (name->id != out.names) {
        u64 id = out.names, digits = 0;
        for (u32 i = 0; i < name->width; i++, id /= 10) digits = digits << 8 | ('0' + id % 10);
        if (id || name->id != names->len) name->id = ~0ull; /* it has one digit more, or had none */
        else name->id = out.names, name->digits = digits;
    }
#else
    if (out.due.width) {
        out.due.id = out.names;
        out.due.digits = load8(out.due_text + 6);
        *name = out.due;
    }
    else if (name->id != out.names) name->id = ~0ull;
#endif
    run->lines = out.names - names->len + out.decls_len - decls->len;
    run->names = names->len = out.names;
    strs->len = out.strs_len;
    us->len = out.us_len;
    decls->len = out.decls_len;
    decl_names->len = out.names_len;
    run->block_order = out.block_order;
    return 1;
}

/* Whether a line that begins so is one of those above. The caller asks again after each run of lines, so more than half of all calls
   are for one that is not. */
INLINE int may_read(const u8 *p, u64 width) {
    if (p[2] == 'i') return p[3] == 'n' ? p[4] == '"' : p[3] == 'e' && (p[8 + width] == 'l' || p[8 + width] == 'p');
    return p[2] == 'a' || p[2] == 'f' || p[2] == 'c' || p[2] == 't' || p[2] == 'd';
}

u8 leaner_read_lines(const u8 *text, u64 len, const Slice *xs, const Slice *copies, Vec *odd, const Slice *longs, Vec *names, Vec *strs, Vec *nums,
                     Vec *us, Vec *decls, Vec *lparams, Vec *decl_names, Vec *by_name, NameSet *set, NextName *name,
                     const Level *levels, u64 levels_len, u64 levels_known, NextLine *st, FastRun *run) {
    const u64 at = st->at + 18;
    if (len < 11 * TEXT_READ || at > len - 11 * TEXT_READ || !may_read(text + at, run->width)) return 0;
    if (__atomic_exchange_n(&taken, 1, __ATOMIC_ACQUIRE)) return 0;
    u8 any = read_owned(text, len, xs, copies, odd, longs, names, strs, nums, us, decls, lparams, decl_names, by_name, set, name,
                        levels, levels_len, levels_known, st, run);
    __atomic_store_n(&taken, 0, __ATOMIC_RELEASE);
    return any;
}
