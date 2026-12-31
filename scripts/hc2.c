/* A second fast checker, linked into the optimised build only: see use_hc2 in build_optimized.py.

   hc2_check answers 0 only if a declaration is well typed. Any other answer means nothing, and then
   src/hc.blood decides, which shares no memory with this file that either of them changes. So
   "stuck", "not equal" and "not handled" are always safe here. Only an acceptance has to be right.

   A value is a term evaluated as far as it goes without unfolding a definition at its head. Equal
   values are one record, so most comparisons are of two numbers. A lambda or function type has the
   values that its body reads next to it. The type of a lambda is a record of its own, V_PIL: for an
   argument x it is the type of what the lambda gives for x. Values never have a variable replaced.

   Two texts of one function mostly give two closures, which only a comparison under a binder finds equal. Three kinds
   come out as one value as they are made: a function or function type that does not read its argument has the value of
   its body, see ev_constant, fun x => f x is f, and a definition that gives one of its arguments is that, see FN_ARG.

   What a term is worth depends on the values it reads and on the universes it names, and on nothing
   else. That is the key of the one memo table, and all of it is compared.

   This file is compiled twice. The usual object has one engine for one thread, at fixed places. With HC2_THREADS
   each worker has an engine of its own: all that an engine writes, G and its scratch memory too, is in one range
   of addresses, which gs gives while that worker is in here. What the workers share is only read.

   Two proofs of one proposition are equal, so what a proof is has no use here but for its type. A let that is a
   proof is V_PROOF with that type, once the text of it is checked. An argument that is a proof by the declared type
   of the constant, see make_mask, is ERASED, one value for all proofs: nobody evaluates such an argument, and what
   differs in nothing else is one value. ERASED does not say its type. Whoever needs that is stopped, but for a
   recursor, whose other arguments say it. Every proof in the text is still checked by infer_spine. No rule of
   reduction takes an erased proof apart, so Acc.rec on one is stuck.

   A local is its number and its type. The number is how many open binders have that type already, and no
   value that is still used has a local of a binder that is closed: comparisons give a bit, function types a
   universe, and lambdas a V_PIL. So a new local is always one that no value at hand has. */
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <asm/prctl.h>
#include <unistd.h>
#ifdef HC2_REPORT /* for measurements: each worker says at its end what it used */
#include <stdio.h>
#endif

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef u64 u64_u __attribute__((aligned(1), may_alias));
#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
#define INLINE static inline __attribute__((always_inline))
#define COLD static __attribute__((noinline, cold))
#define COLD_END _Noreturn static __attribute__((noinline, cold))
#define NOINLINE static __attribute__((noinline)) PN
/* Functions of this file save no register for whoever calls them: most calls are recursive, and the one who
   calls knows what it still needs. */
#if defined(__clang__) && !defined(HC2_PLAIN_CALLS)
#define PN __attribute__((preserve_none))
#else
#define PN
#endif
register char *the_sp __asm__("rsp"); /* without the address of a frame no function needs a frame pointer */
#if defined(__AVX512VBMI2__) && defined(__VAES__) && !defined(HC2_NARROW)
#define WIDE 1
#else
#define WIDE 0
#endif

/* ---- What Blood gives. The layouts are checked below and in Hc2Tables.make of src/hc2.blood. */
typedef struct { u64 info; u32 range, a, b, c, d; u8 arg, flags, tag, shared; } Expr;
_Static_assert(sizeof(Expr) == 32 && offsetof(Expr, arg) == 28 && offsetof(Expr, flags) == 29 && offsetof(Expr, tag) == 30
               && offsetof(Expr, shared) == 31 && offsetof(Expr, d) == 24, "ExprNode");
enum { E_BVAR, E_FVAR, E_SORT, E_CONST, E_APP, E_LAM, E_PI, E_LET, E_NAT, E_BIG, E_STR, E_PROJ };
_Static_assert(E_NAT == 8 && E_BIG == 9 && E_STR == 10 && E_PROJ == 11, "see shared_safe");
enum { BINDER = 3, BY_INSTANCE = 3, HAS_FVAR = 4, HAS_PARAM = 8 };
#define OVER (1ull << 63)
#define REST (~OVER)
typedef struct { u32 tag, a, b, has_param; } Level; /* tag: 0 zero, 1 succ, 2 max, 3 imax, 4 param */
/* One for each declaration. kind: axiom, def, opaque, theorem, quot, inductive, constructor, recursor. */
typedef struct {
    u8 kind, quot, natop, flags;
    u32 name, params, nparams_u, type, value, rank, order;
    union {
        struct { u32 np, ctor, nctors, nidx; } ind;             /* ctor: the first one, a declaration */
        struct { u32 np, ind, nf, cidx; } ctor;                 /* ind: a declaration */
        struct { u32 np, motives, minors, nidx, rules, nrules, name_ind, pad; } rec;
        u32 w[8];
    };
} Decl;
_Static_assert(sizeof(Decl) == 64, "a declaration has 16 words");
enum { K_AXIOM, K_DEF, K_OPAQUE, K_THM, K_QUOT, K_IND, K_CTOR, K_REC };
enum { D_PROJ = 1, D_ETA = 2, D_K = 4, D_EXPANDS = 8, D_REGULAR = 16 };
typedef struct { u32 ctor, nf, rhs; } Rule;
typedef struct { u32 key, lv, val, pad; } Atom; /* the value of a constant or universe for a list of universes; key: ATOM_KEY of the term */
#define NONE 0xffffffffu
typedef struct {
    const Expr *exprs; u64 nexprs;
    const u32 *us; u64 nus;
    const Level *levels; u64 nlevels;
    const Decl *decls; u64 ndecls;
    const u32 *by_name; u64 nnames;
    const u32 *params; u64 nparams;
    const Rule *rules; u64 nrules;
    u32 nat, zero, succ, string, btrue, bfalse, quot_mk, modern; /* declarations, or NONE */
    /* The literals above 64 bits: for each the place of its words in the same table, there their number, then the words. */
    const u32 *bigs; u64 nbigs;
    /* The texts in the same way, there the number of bytes, then the bytes. */
    const u32 *texts; u64 ntexts;
    /* Declarations that strings are made of, or NONE. */
    u32 of_list, chr, chr_of, cons, nil, bytes_mk, byte, byte_of, array_mk;
    u64 huge; /* how many bytes of the tables may take huge pages, see ask_huge */
} Hc2Env;

#ifdef HC2_THREADS
#define hc2_new hc2_new_threads
#define hc2_free hc2_free_threads
#define hc2_clear hc2_clear_threads
#define hc2_check hc2_check_threads
#define hc2_stat hc2_stat_threads
#define leaner_hc2 leaner_hc2_threads
#define HC2_NAME(x) "hc2_threads_" x
#else
#define HC2_NAME(x) "hc2_" x
#endif

/* ---- Places. Each range has more addresses than it may use, and the last page cannot be touched. */
#if defined(__SANITIZE_THREAD__)
#define THREAD_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define THREAD_SANITIZED 1
#endif
#endif
#ifndef THREAD_SANITIZED
#define THREAD_SANITIZED 0
#endif
#if defined(__SANITIZE_ADDRESS__) || THREAD_SANITIZED
#define SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SANITIZED 1
#endif
#endif
#ifndef SANITIZED
#define SANITIZED 0
#endif
/* Whether each engine calls on a stack of its own, below which is a place that nothing can touch. Then no function
   looks how much is left: see "The stack". Not with the tools that want to know the stack, nor for tests with little room. */
#if !defined(HC2_FLAT) && !defined(HC2_SMALL) && !SANITIZED
#define OWN_STACK 1
#else
#define OWN_STACK 0
#endif
/* What is below the frames for those that are put there without a look, see frame_fits. */
#ifdef HC2_SMALL
#define SPARE 0ul
#else
#define SPARE (16ul << 30)
#endif
/* With HC2_THREADS the workers have one table of the values, and all else that says something of a value alone, at
   HC2_BASE: see "What the workers share". What is a worker's own is at OWN_BASE, where it has reserved room. */
#ifdef HC2_THREADS
#undef HC2_BASE
#ifdef HC2_FLAT
static u64 shared_base;
#define HC2_BASE shared_base
#else
#define HC2_BASE 0x30000000000ul
#endif
#define OWN_BASE (G.own)
#else
#ifndef HC2_BASE
#define HC2_BASE 0x20000000000ul
#endif
#define OWN_BASE HC2_BASE
#endif
/* The tables are addressed from the segment register gs, which this program has no other use for. So an
   instruction needs no register for where a table is. What begins within 2 GB on either side can also have
   its place in the instruction. For values and records that place is part of their ids. HC2_FLAT is the
   same without the register, for tools that don't know about it. */
#ifdef HC2_FLAT
#define GS
#define OFF(x) (HC2_BASE + (x))
#define FLAT(p) (p)
#else
#define GS __seg_gs
#define OFF(x) (x)
#define FLAT(p) ((const u32 *)(HC2_BASE + (u64)(p)))
#endif
#define GB (1ll << 30)
#define MEMO_AT (-2 * GB) /* first, as with one thread and AVX-512 it has all that is below the base */
#define EQS_AT (GB + (736 << 20))
#define LV_MEMO_BITS 18
#define LV_PAIR_BITS 16
/* What a level is for a list of universes; and of two levels the maximum, or with KEY_IMAX the imax. */
#define LV_MEMO_AT (2 * GB - (40 << 20))
#define LV_PAIRS_AT (2 * GB - (30 << 20))
#define FIELDS_AT (2 * GB - (16 << 20))
#define SIDE_AT (2 * GB - (2 << 20)) /* what is above 2 GB of it is reached by the id */
#define SIDE_MOST (GB / 4 * 3 - (1 << 20))
#define LV_MEMO(key) ((Known OWN_GS *)OWN_AT(LV_MEMO_AT) + ((key) * 0x9e3779b97f4a7c15ull >> (64 - LV_MEMO_BITS)))
#define LV_PAIR(key) ((Known OWN_GS *)OWN_AT(LV_PAIRS_AT) + ((key) * 0x9e3779b97f4a7c15ull >> (64 - LV_PAIR_BITS)))
#define KEY_IMAX (1ull << 63)
#define TAB_AT (1ll << 20)
#define FACTS_AT (GB + (320 << 20)) /* with AVX-512, see Slot */
#ifdef HC2_THREADS
#define NO_RECORD_AT (-GB / 2) /* what an empty place for a record names: see "The memo table" */
#define RECORDS_AT (VALS_AT + 6 * GB + (1 << 20)) /* where a worker has its spare room below the frames */
#define RECORDS_MAX (4ul << 30)
#define RECORD_ID(at) (((at) - NO_RECORD_AT) >> 3)
#endif
#define MEMO4_AT (GB + (2 << 20))
#define ATOMS_AT (WIDE ? MEMO4_AT : -GB / 4) /* with AVX-512 there are no small lines, and else fewer large ones */
#define SPINES_AT (GB / 4 * 11 + (4 << 20)) /* from 2 to 4 GB, as their ids are these places */
#define VALS_AT (4 * GB)
#ifndef HC2_THREADS
#define FRAMES_AT (0x5000000000ul + SPARE)
#define LEVELS_AT 0x5800000000ul
#define SUP_OF_AT 0x6000000000ul
#define SUPS_AT 0x6800000000ul
#else /* closer together: each worker reserves all from LOWEST to HIGHEST, and so does what they share */
#define STATE_AT VALS_AT /* with the worker's own: what the values are for all, see own_state */
#define FRAMES_AT (26 * GB + (1 << 20)) /* with SPARE before it */
#define LEVELS_AT (27 * GB)
#define SUP_OF_AT (28 * GB)
#define SUPS_AT (29 * GB)
#define LOWEST MEMO_AT
#define HIGHEST (30 * GB + (2 << 20)) /* a whole number of huge pages, which Linux then puts at the start of one */
#endif
#ifndef VALS_MAX
#define VALS_MAX (6ul << 30)
#endif
#define FRAMES (OWN_BASE + FRAMES_AT)
#define LEVELS (HC2_BASE + LEVELS_AT)
#define SUP_OF (OWN_BASE + SUP_OF_AT)
#define SUPS (OWN_BASE + SUPS_AT)
#ifndef VALS_KEEP /* above this everything is forgotten before the next declaration */
/* 2 GB are left for one declaration, and the table of the values is large enough for as many of the usual size */
#define VALS_KEEP (4096ul << 20)
#endif
#ifdef HC2_THREADS
#define SPINES_MAX (1264ul << 20)
#define FRAME_WORDS (1ul << 24)
#define LEVELS_MAX (1ul << 28)
#define SUPS_MAX (1ul << 30)
#elif !defined(HC2_SMALL) /* for tests under a limit of the address space */
#define SPINES_MAX (1264ul << 20)
#define FRAME_WORDS (1ul << 24)
#define LEVELS_MAX (1ul << 28)
#define SUPS_MAX (4ul << 30)
#else
#define SPINES_MAX (64ul << 20)
#define FRAME_WORDS (1ul << 20)
#define SUPS_MAX (64ul << 20)
#define LEVELS_MAX (1ul << 24)
#endif
#ifdef HC2_EXPRS /* the optimised build has them at a fixed address, which hc2_new checks */
/* A symbol for the same number, as LLVM would put the number in a register, see ISTAB. */
extern const Expr EX[] __asm__("hc2_exprs");
__asm__(".set hc2_exprs, 0x70000010");
_Static_assert(HC2_EXPRS == 0x70000010, "where hc2_exprs is");
#else
#define EX (G.env.exprs)
#endif

enum { V_SORT = 1, V_LOCAL, V_CONST, V_APP, V_PI, V_LAM, V_PIL, V_PROJ, V_NAT, V_STR, V_LIST, V_PROOF, V_ERASED }; /* the last two are proofs */
#define ERASED ((u32)(VALS_AT >> 3)) /* the only value with the tag V_ERASED, before all others */
enum { F_KNOWN = 1, F_OPEN = 2 }; /* whether it has a local, once asked */
enum { F_INERT = 4 }; /* of a constant, once `inert` found that: no rule is for it, whatever it is applied to */
enum { F_USUAL = 8 }; /* of a head, once `one_way_up` found that: an application of it stays as it is made, with every argument evaluated */
typedef struct {
    u8 tag, flags; u16 n;
    u32 a, b, c;
    u32 ty, core, wh, delta;
    u32 x[];
} Val; /* SORT a level; LOCAL a number, b type; CONST a declaration, x its universes, core their list with names, see decl_lv; APP a head, x arguments;
          PI, LAM a domain, b body, c universes, x what the body reads; PIL a domain, b lambda;
          PROJ a declaration, b index, c value; NAT a, b low and high, or from 64 bits on a words in x, see mk_num; STR a text; LIST x words; PROOF a type; ERASED nothing */
_Static_assert(sizeof(Val) == 32, "a value begins with 32 bytes");

#define NEAR 16
/* `first` and `head` are how the value begins, if the head is one. */
typedef struct { u32 first, head; u16 bytes, terms; u8 n, kind; u16 low; u8 pos[16]; u32 x[]; } Spine;
/* `bytes` is the room for the value. After the arguments x has zeros up to 8 or 16 words. A byte of `pos` that is for a variable near has 0xf0 and which one.
   For AVX2 any other byte is 0. For AVX-512 it is which word of x it is for: then bit 4 says where a word comes from,
   and the 4 below it which one that is.
   What tells the first words of a value from others: for AVX2 `low` is where in `low_words` the mask for x is. For AVX-512
   it is SAME_OF, see same_bytes, in the 8 bytes of `pos` that a record with at most 8 arguments does not need. */
#define SAME_OF(s) (*(const volatile u64 GS *)((s)->pos + 8)) /* or Clang takes it out of the vector with `pos`, by two instructions */
_Static_assert(offsetof(Spine, pos) == 16 && offsetof(Spine, x) == 32, "a record");
#define MOST_KEPT 16 /* arguments in a record */
/* What the head is. FLAT: and there are at most 8 arguments, none of which has to be evaluated, see ev_flat. With AVX-512
   only a VALUE can be that, and the number of the record says it too, see FLAT_V. MANY is added if there are more than 8. */
enum { H_FLAT_VALUE, H_VALUE, H_FLAT_ATOM, H_ATOM, H_FLAT_VAR, H_VAR, H_LONG = 7, H_SUCC = 9, H_TERM = 11, H_UP = 13, H_MANY = 17 };

typedef struct { u32 v[12]; u32 of[2], val, ty; } Memo; /* of: the term and the universes */
typedef union { struct { u32 val, ty; }; u64 both; } Facts; /* for AVX-512, see Slot */
typedef struct { u32 v[4]; u32 of[2], val, ty; } Memo4;

/* Errors. Zero is none. */
enum { S_STEPS = 1, S_STACK, S_WIDE, S_VISIBLE, S_TYPE, S_LEVEL, S_ROOM, S_KIND, S_MISMATCH, S_FRAME, S_SHAPE };

/* Numbers above 64 bits: at most MOST_LIMBS words of 32 bits, the lowest first. See mk_num. */
#define MOST_LIMBS 131072 /* the powers that grind makes: up to 2^2,522,070 in Mathlib */
typedef struct { u32 n, w[MOST_LIMBS + 10]; } Num;
/* The most variables that a term with OVER may read, and the most arguments of an application: some loops look for
   room for a frame before they put all of them there. */
#define MOST_VARS 65536u
#define MOST_LONG 2000
typedef struct { u32 v[63], id; } List; /* see many_key */
typedef struct { u64 at, bytes; } Range;

#ifdef HC2_THREADS
#define FIELD_BITS 16
#else
#define FIELD_BITS 18
#endif
#define FIELDS (1ul << FIELD_BITS)

#define SEEN (1u << 15)
#define SCOPES 4096
struct Big {
    List lists[1 << 13] __attribute__((aligned(64)));
    Num nums[7]; /* too large for the stack: two for num_div, four for the results of big_op, one for big_literal */
    u32 parts[2][MOST_LIMBS + 2]; /* for num_div */
    u32 long_app[MOST_LONG + 96], long_vals[MOST_VARS + 64]; /* for join_long and wide_closure */
};
struct Field { u32 ind, s, val; u8 idx, need; u16 most; }; /* see field */
_Static_assert(sizeof(struct Field) == 16, "four in a line");
typedef struct { u64 key; u32 val, pad; } Known;
#define LANES (WIDE ? 16u : 8u) /* words in a vector */
struct Engine {
    Hc2Env env;
    char *stack;        /* below this address nothing may call; with OWN_STACK its lowest one */
    u64 stack_bytes, fewer;
    int64_t steps;
    u32 *fsp;           /* the lowest word of the frames in use */
    u32 scope;          /* binders open, those that something reads */
    u64 sup_top; /* in units of 8 bytes */
    u32 visible, max_order;
    u32 second;         /* the term that is the variable 1, see ev_constant, or NONE */
    struct Catch *catch; /* the innermost, or 0 */
    u32 err, trying, broken, full; /* broken: a fault ended the last check, anywhere; full: some table had no room since the last clear */
    u64 top, vals_end;  /* of the values, in bytes, and how far they may go: see hc2_check */
    u64 spine_top;
    u64 tab_mask, nvals, memo_mask, memo4_mask, eqs_mask;
    u32 atom_mask;
#ifdef HC2_THREADS
    u64 own_mask, own4_mask; /* for the lines that only this worker has */
    u64 record_top, record_end; /* its part of the records for all, in units of 8 bytes */
    u32 list_end;       /* the last number of a list that it may give, see many_key */
#endif
    u64 *pmask;         /* for each declaration: which arguments are proofs, and what an application is; with several workers one table for all */
#ifdef HC2_THREADS
    struct Masking { struct Masking *up; u32 d; } *masking; /* those that this worker is about to find */
#else
    u32 begins;         /* within hc2_new: the tables are still as the kernel gave them */
#endif
    u32 live;
    /* levels */
    u64 lv_top; u32 *lv_tab; u32 lv_mask, nlv;
    u32 *atom_tab; u64 *atoms; u32 natoms;
    u32 *lv_closed;
    u64 *failed;        /* pairs whose arguments were compared in vain */
    struct Fn { u8 kind, k, i, up; u32 body; u32 a, b, c, d; } *fns; /* by declaration, see fn_new */
    u32 *rule_bodies;   /* see rule_new */
    u32 *pool; u32 npool;
    struct Seen { u32 row, dom, used, x, next, pad[3]; } *seen; u32 rows;
    u32 open[LANES + SCOPES], number[SCOPES]; /* for each its type, after LANES words that stay 0, and what mk_local gave it */
    u64 clears;
    u32 own_names[4], own_n, own_lv; /* see own_universes */
    Range places[20];
    u32 nplaces, last_list;
#ifdef HC2_THREADS
    u64 own;            /* OWN_BASE */
    u32 *frame_low;
    u64 spine_end;      /* of the part of the records that is this worker's, as vals_end is of the values */
    u32 epoch, wid;     /* what shared_clear counts; which worker it is, from 1 */
    u32 begun;          /* how often the thread asked for it and has not given it back */
#endif
#ifdef HC2_COUNT
    u64 count[32];
#endif
#ifndef HC2_THREADS
    struct Big big_;
#else /* each thread of the program has a G, so what is large is where the worker's tables are */
    struct Big *big;
#endif
};
/* A worker's G is the thread's: an access costs what one to a fixed place does. */
#ifndef HC2_THREADS
static struct Engine G __attribute__((aligned(64)));
#define BIG (G.big_)
#else
static _Thread_local struct Engine G __attribute__((aligned(64)));
#define BIG (*G.big)
#endif
/* A table that each worker has its own of: there it has no fixed place. */
#ifdef HC2_THREADS
#define OWN_GS
#define OWN_AT(x) (G.own + (u64)(x))
#else
#define OWN_GS GS
#define OWN_AT(x) OFF(x)
#endif
#ifdef HC2_COUNT
#define COUNT(i, k) (G.count[i] += (k))
#else
#define COUNT(i, k) ((void)0)
#endif

#ifdef HC2_THREADS
#define VALS_TOP (*(const volatile u64 *)&S.top)
#else
#define VALS_TOP G.top
#endif
#ifdef HC2_ASSERT
#define V(id) ((Val GS *)OFF(8 * is_id(id, 2, VALS_TOP / 8)))
#elif !defined(HC2_FLAT)
/* By a symbol that is 0, or LLVM takes a shift to have 8 times the id in a register for each part that is at no distance. */
extern char GS hc2_values[] __asm__("hc2_values");
__asm__(".set hc2_values, 0");
#define V(id) ((Val GS *)(hc2_values + 8 * (u64)(id)))
#else
#define V(id) ((Val GS *)OFF(8 * (u64)(id)))
#endif
#ifdef HC2_ASSERT /* for tests: an id is that of an expression, a value or a record */
static inline u64 is_id(u64 id, u64 step, u64 end) { if (id % step || id >= end) __builtin_trap(); return id; }
#define E(id) ((const Expr *)((const char *)EX + 8 * is_id(id, 4, G.env.nexprs * 4)))
#else
#define E(id) ((const Expr *)((const char *)EX + 8 * (u64)(id)))
#endif
#define SIDE_OF(id) (*(u32 GS *)OFF(SIDE_AT + (u64)(id)))
#define SIDE_BYTES(n) ((n) * 4 + 64)
#define save_side(e, v) (SIDE_OF(e) = (v))
#define SP(id) ((Spine GS *)OFF((u64)(id)))
/* The table of the values: their ids, 0: free. */
#ifdef HC2_FLAT
#define ISTAB ((u32 *)OFF(TAB_AT))
#else
/* A symbol for the same number. LLVM puts a large number in a register ahead of its uses, and a symbol in the instruction. */
extern u32 GS ISTAB[] __asm__("hc2_istab");
__asm__(".set hc2_istab, 0x100000");
_Static_assert(TAB_AT == 0x100000, "where hc2_istab is");
#endif

/* ---- A stop. It ends the check, or what the innermost TRY is around, and does not come back. So nothing below asks
   whether there was one: what SURE is around gives no 0, and the tests for it that are left there become no code.
   Whatever may be half done in a table when a stop comes must be right for who finds it: nothing is written before the
   value is there, but for fn_new, where nothing stops, and make_mask, which catches all of them.
   TRY gives 1, and 0 when it is come back to. Variables that change in between must be volatile. TRIED ends it. */
#ifdef HC2_VERIFY /* for tests: now and then a value or a field that a table has is found once more, see checked and field */
static _Thread_local u32 verifying; /* 1 for a value, 2 for a field */
#define IF_VERIFIED(...) __VA_ARGS__
#else
#define IF_VERIFIED(...)
#endif
struct Catch {
#if THREAD_SANITIZED
    long at[32];
#else
    void *at[5];
#endif
    struct Catch *up;
    u32 *fsp, scope, trying IF_VERIFIED(, busy); /* what comes back with a stop */
};
#if THREAD_SANITIZED /* it must see the jump */
#include <setjmp.h>
#define MARK(at) _setjmp(*(jmp_buf *)(at))
#define JUMP(at) longjmp(*(jmp_buf *)(at), 1)
#else
#define MARK(at) __builtin_setjmp(at)
#define JUMP(at) __builtin_longjmp(at, 1)
#endif
#define TRY(c) ((c).up = G.catch, (c).fsp = G.fsp, (c).scope = G.scope, (c).trying = G.trying, IF_VERIFIED((c).busy = verifying,) G.catch = &(c), !MARK((c).at))
#define TRIED(c) (G.catch = (c).up)
COLD_END void leave_check(void);
COLD_END void stop_(u32 code) {
    if (code == S_ROOM) { G.full = 1; G.vals_end = G.top; } /* and there is none for others, see mk_num */
    G.err = code;
    struct Catch *c = G.catch;
    if (!c) leave_check();
    G.catch = c->up;
    G.fsp = c->fsp;
    G.scope = c->scope;
    G.trying = c->trying;
    IF_VERIFIED(verifying = c->busy;)
    JUMP(c->at);
}
#define stop(code) ({ stop_(code); 0u; })
/* The same as the last call of a function, which so needs no frame for it: Clang knows of `stop` that it does not come
   back, and makes no jump of it. */
static PN __attribute__((noinline, cold)) u32 stop_last(u32 code) {
    __asm__("" : "+r"(code));
    if (code) stop_(code);
    __asm__("" : "+r"(code)); /* nor may it know that this is 0 */
    return code;
}
#ifdef HC2_ASSERT
#define SURE(x) ({ u32 sure_ = (x); if (!sure_) __builtin_trap(); sure_; })
#else
#define SURE(x) ({ u32 sure_ = (x); if (!sure_) __builtin_unreachable(); sure_; })
#endif
#define intern(...) SURE((intern)(__VA_ARGS__))
#define intern_wide(...) SURE((intern_wide)(__VA_ARGS__))
#define intern_many(...) SURE((intern_many)(__VA_ARGS__))
#define mk(...) SURE((mk)(__VA_ARGS__))
#define mk_app(...) SURE((mk_app)(__VA_ARGS__))
#define mk_nat(...) SURE((mk_nat)(__VA_ARGS__))
#define mk_const(...) SURE((mk_const)(__VA_ARGS__))
#define mk_num(...) SURE((mk_num)(__VA_ARGS__))
#define big_op(...) SURE((big_op)(__VA_ARGS__))
#define nat_succ(...) SURE((nat_succ)(__VA_ARGS__))
#define nat_pred(...) SURE((nat_pred)(__VA_ARGS__))
#define big_literal(...) SURE((big_literal)(__VA_ARGS__))
#define join(...) SURE((join)(__VA_ARGS__))
#define join_bare(...) SURE((join_bare)(__VA_ARGS__))
#define join_long(...) SURE((join_long)(__VA_ARGS__))
#define lv_intern(...) SURE((lv_intern)(__VA_ARGS__))
#define lv_atom(...) SURE((lv_atom)(__VA_ARGS__))
#define lv_max(...) SURE((lv_max)(__VA_ARGS__))
#define lv_one(...) SURE((lv_one)(__VA_ARGS__))
#define lv_param(...) SURE((lv_param)(__VA_ARGS__))
#define lv_succ(...) SURE((lv_succ)(__VA_ARGS__))
#define lv_imax_param(...) SURE((lv_imax_param)(__VA_ARGS__))
#define lv_imax(...) SURE((lv_imax)(__VA_ARGS__))
#define lv_find(...) SURE((lv_find)(__VA_ARGS__))
#define level(...) SURE((level)(__VA_ARGS__))
#define level_new(...) SURE((level_new)(__VA_ARGS__))
#define atom_new(...) SURE((atom_new)(__VA_ARGS__))
#define atom_first(...) SURE((atom_first)(__VA_ARGS__))
#define atom_odd(...) SURE((atom_odd)(__VA_ARGS__))
#define atom_rest(...) SURE((atom_rest)(__VA_ARGS__))
#define atom_in(...) SURE((atom_in)(__VA_ARGS__))
#define atom_of(...) SURE((atom_of)(__VA_ARGS__))
#define atom_miss(...) SURE((atom_miss)(__VA_ARGS__))
#define atom(...) SURE((atom)(__VA_ARGS__))
#define ev_miss(...) SURE((ev_miss)(__VA_ARGS__))
#define ev_app(...) SURE((ev_app)(__VA_ARGS__))
#define ev_app_at(...) SURE((ev_app_at)(__VA_ARGS__))
#define ev_other(...) SURE((ev_other)(__VA_ARGS__))
#define ev(...) SURE((ev)(__VA_ARGS__))
#define ev_beta(...) SURE((ev_beta)(__VA_ARGS__))
#define beta_ready(...) SURE((beta_ready)(__VA_ARGS__))
#define ev_long(...) SURE((ev_long)(__VA_ARGS__))
#define ev_unusual(...) SURE((ev_unusual)(__VA_ARGS__))
#define ev_once(...) SURE((ev_once)(__VA_ARGS__))
#define ev_head(...) SURE((ev_head)(__VA_ARGS__))
#define ev_spine(...) SURE((ev_spine)(__VA_ARGS__))
#define ev_flat(...) SURE((ev_flat)(__VA_ARGS__))
#define ev_direct(...) SURE((ev_direct)(__VA_ARGS__))
#define ev_kept(...) SURE((ev_kept)(__VA_ARGS__))
#define ev_let(...) SURE((ev_let)(__VA_ARGS__))
#define ev_constant(...) SURE((ev_constant)(__VA_ARGS__))
#define ev_eta(...) SURE((ev_eta)(__VA_ARGS__))
#define ev_first(...) SURE((ev_first)(__VA_ARGS__))
#define long_spine(...) SURE((long_spine)(__VA_ARGS__))
#define make_spine(...) SURE((make_spine)(__VA_ARGS__))
#define wide_closure(...) SURE((wide_closure)(__VA_ARGS__))
#define inst(...) SURE((inst)(__VA_ARGS__))
#define apply(...) SURE((apply)(__VA_ARGS__))
#define inst_pis(...) SURE((inst_pis)(__VA_ARGS__))
#define as_sort(...) SURE((as_sort)(__VA_ARGS__))
#define sort_of(...) SURE((sort_of)(__VA_ARGS__))
#define mk_local(...) SURE((mk_local)(__VA_ARGS__))
#define open_with(...) SURE((open_with)(__VA_ARGS__))
#define type_new(...) SURE((type_new)(__VA_ARGS__))
#define type_of(...) SURE((type_of)(__VA_ARGS__))
#define whnf(...) SURE((whnf)(__VA_ARGS__))
#define whnf_new(...) SURE((whnf_new)(__VA_ARGS__))
#define whnf_core(...) SURE((whnf_core)(__VA_ARGS__))
#define core_new(...) SURE((core_new)(__VA_ARGS__))
#define core_steps(...) SURE((core_steps)(__VA_ARGS__))
#define proj_type(...) SURE((proj_type)(__VA_ARGS__))
#define const_type(...) SURE((const_type)(__VA_ARGS__))
#define nat_value(...) SURE((nat_value)(__VA_ARGS__))
#define nat_op(...) SURE((nat_op)(__VA_ARGS__))
#define unfold(...) SURE((unfold)(__VA_ARGS__))
#define field(...) SURE((field)(__VA_ARGS__))
#define field_new(...) SURE((field_new)(__VA_ARGS__))
#define proj_step(...) SURE((proj_step)(__VA_ARGS__))
#define direct_field(...) SURE((direct_field)(__VA_ARGS__))
#define cases_step(...) SURE((cases_step)(__VA_ARGS__))
#define step(...) SURE((step)(__VA_ARGS__))
#define iota(...) SURE((iota)(__VA_ARGS__))
#define rule_applied(...) SURE((rule_applied)(__VA_ARGS__))
#define infer(...) SURE((infer)(__VA_ARGS__))
#define infer_app(...) SURE((infer_app)(__VA_ARGS__))
#define infer_new(...) SURE((infer_new)(__VA_ARGS__))
#define infer_other(...) SURE((infer_other)(__VA_ARGS__))
#define infer_at(...) SURE((infer_at)(__VA_ARGS__))
#define type_value(...) SURE((type_value)(__VA_ARGS__))
#define check_kept(...) SURE((check_kept)(__VA_ARGS__))
#define check_other(...) SURE((check_other)(__VA_ARGS__))
#define check_arg(...) SURE((check_arg)(__VA_ARGS__))
/* ---- What the workers share. A value has one id for all of them, and so has a level. What is found out about a value
   stays with it, as for one thread: its type, what it reduces to, whether two are equal. Each of these is the same
   whoever finds it, and is written as one word, so a worker that reads it has all of it or nothing. Nothing shared is
   written before what it names is complete:
   - A new value is made in a part of the values that only this worker fills, and then put into the table of the ids by
     one instruction that fails if the place was taken in the meantime. Then the worker looks at what took it, and
     goes on from there; what it made itself is left where it is, and nobody finds it.
   - A record of an application is made in the same way, and SIDE_OF names it afterwards. Two workers may make one
     each for a term: they say the same.
   - Levels are few. Whoever finds none takes the lock, looks again, and adds it.
   - Which arguments of a declaration are proofs has no ids in it, so it also stays when all is forgotten, see make_mask.
   The tables whose places are taken again by other keys stay with each worker. What they say of a term under
   values is also the same whoever finds it, and two kinds of it are worth more than it costs to give them to all:
   the type of a term, see "The memo table", and the value of a constant for a list of universes, see atom_in. Those are in
   tables of numbers of records: each record is made like a value, and the last one that has a place is found there.
   A worker that is behind others reads values that say something of declarations it must not know yet, but only finds
   them through its own terms: `safe` says for which declarations that cannot be, see shared_safe.
   When the values are used up, all is forgotten at once, while no worker is in a check: see shared_enter. */
#define VAL_BYTES(n) ((32 + 4 * (u64)(n) + 15) & ~15ull)
#ifdef HC2_THREADS
#include <sched.h>
static struct Shared {
    volatile u32 lock;              /* who adds a level or takes room: its `wid`, or 0 */
    volatile u32 clearing, full;    /* one waits to forget all; and that should be done */
    u64 places_bytes, places4_bytes, atoms_bytes; /* the tables that name records */
    u64 record_top; u32 last_list;  /* what is given out of these records, in units of 8 bytes, and of the numbers of lists */
    u32 active;                     /* how many are in a check */
    volatile u32 epoch;             /* how often all was forgotten */
    u64 top, vals_most, spine_top;  /* what is given out of the values and the records, and where the values end */
    u64 tab_mask, eqs_mask, part, spine_part, keep;
    u64 lv_top; u32 nlv, natoms, lv_mask;
    u32 *lv_tab, *atom_tab, *lv_closed;
    u64 *atoms;
    u8 *safe;                       /* for each declaration */
    u64 *pmask;                     /* see make_mask */
    u64 nlevels;
    u32 users, live;
    u64 nexprs, ndecls; const void *exprs, *decls; /* what it was made for */
    u64 own_huge;                   /* how much each worker may ask for, see ask_huge */
    Range places[12];
    u32 nplaces;
    u64 clears;
    const void *us, *params; u64 nus, nparams; /* already checked by env_tables_fit */
    pthread_t pref_th[6];
    u32 npref, pref_stop;
    /* Streaming parse+check pipeline state (only active when streaming != 0). */
    u32 streaming;
    u64 st_est_exprs, st_max_exprs, st_max_decls, st_max_levels, st_max_us, st_max_params, st_max_rules, st_max_names;
    u64 st_big_offs_cap, st_big_data_cap, st_text_offs_cap, st_text_data_cap;
    Decl *st_decls;
    Level *st_levels;
    u32 *st_us, *st_params, *st_by_name;
    Rule *st_rules;
    u32 *st_big_offs, *st_big_data, *st_text_offs, *st_text_data;
    u64 raw_exprs, raw_decls, raw_nlevels, raw_nus, raw_nparams, raw_nrules, raw_nnames;
    u64 raw_nbigs, raw_big_data, raw_ntexts, raw_text_data;
    u64 pub_exprs, pub_decls, pub_nlevels, pub_nus, pub_nparams, pub_nrules, pub_nnames;
    u64 pub_nbigs, pub_ntexts;
    u64 safe_top, safe_at, safe_named, safe_by_tag[16], safe_first, safe_some, safe_seen;
    int safe_bad, safe_busy;
    struct { u64 addr, bytes, chunks; } st_pref[6];
    u32 st_npref, st_pref_total, st_pref_next;
    Hc2Env st_env;
    u64 st_next_decl;
    u32 *st_deferred;
    u64 st_ndeferred, st_deferred_cap;
    u64 st_accepted[1024];
} S;
static pthread_mutex_t stream_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t stream_cv = PTHREAD_COND_INITIALIZER;
static u32 stream_state; /* 0: pending begin, 1: active, 2: aborted before begin */
static u32 stream_done;  /* 0: parsing, 1: parse EOF ok, 2: parse error/abort */
static u32 stream_waiters;
static u32 stream_workers_active;
static pthread_mutex_t shared_users = PTHREAD_MUTEX_INITIALIZER;
INLINE void shared_lock(void) {
    u32 me = G.wid;
    for (;;) {
        u32 none = 0;
        if (__atomic_compare_exchange_n(&S.lock, &none, me, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return;
        __builtin_ia32_pause();
    }
}
INLINE void shared_unlock(void) { __atomic_store_n(&S.lock, 0, __ATOMIC_RELEASE); }
/* After a fault anywhere: the lock is free again. What it was taken for is complete at every instruction. */
__attribute__((unused)) static void shared_recover(void) { if (S.lock == G.wid) shared_unlock(); }
/* Room for a value of n words in a new part of the values, where this worker goes on after it. 0 if there is none. */
COLD u64 vals_more(u64 n) {
    if (G.full) return 0;
    u64 size = VAL_BYTES(n), part = size + 256 > S.part ? size + 256 : S.part, at = 0;
    shared_lock();
    if (S.top + part <= S.vals_most) { at = S.top; S.top = at + part; }
    shared_unlock();
    if (!at) { S.full = 1; return 0; }
    G.vals_end = at + part - 128; /* what is written past the end of a value stays in the part */
    G.top = at + size;
    return at;
}
COLD u64 spines_more(void) {
    u64 at = 0;
    shared_lock();
    if (S.spine_top + S.spine_part <= SPINES_AT + SPINES_MAX - 4096) { at = S.spine_top; S.spine_top = at + S.spine_part; }
    shared_unlock();
    if (!at) { S.full = 1; return 0; }
    G.spine_end = at + S.spine_part - 128;
    return G.spine_top = at;
}
/* Room for `size` units in a new part of the records of lines, or 0. */
#define RECORD_PART (1u << 13)
COLD u64 records_more(u64 size) {
    u64 at = 0;
    shared_lock();
    if (S.record_top + RECORD_PART <= RECORD_ID(RECORDS_AT + RECORDS_MAX)) { at = S.record_top; S.record_top = at + RECORD_PART; }
    shared_unlock();
    if (!at) { S.full = 1; return 0; }
    G.record_end = at + RECORD_PART;
    G.record_top = at + size;
    return at;
}
/* More numbers for lists, which no other worker has. */
#define LIST_PART (1u << 16)
COLD int lists_more(void) {
    int ok;
    shared_lock();
    if ((ok = S.last_list <= ~0u - LIST_PART)) { G.last_list = S.last_list; G.list_end = S.last_list += LIST_PART; }
    shared_unlock();
    if (!ok) S.full = 1;
    return ok;
}
/* Puts the id in a place of the table where `none`, which is 0, was read. Gives 0 if another worker has put one there since. */
INLINE int tab_take(u64 at, u32 none, u32 id) {
#ifdef HC2_FLAT
    return __atomic_compare_exchange_n((u32 *)OFF(TAB_AT) + at, &none, id, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
#else
    int ok;
    __asm__("lock cmpxchgl %[id], %%gs:%c[tab](,%[at],4)" : "=@ccz"(ok), "+a"(none) : [id] "r"(id), [at] "r"(at), [tab] "i"(TAB_AT) : "memory");
    return ok;
#endif
}
#define RECORD_ROOM(id, bytes) (likely((id) + (bytes) <= G.spine_end) || ((id) = spines_more()))
#else
#define vals_more(n) ((void)(n), 0ul)
#define RECORD_ROOM(id, bytes) likely((u32)(id) <= (u32)(SPINES_AT + SPINES_MAX - 4096))
#endif

/* Counts a step: whether there was none left. In one instruction, where Clang makes a load and a store of it. */
INLINE int no_step(void) {
    int none;
    __asm__("decq %0" : "+m"(G.steps), "=@ccs"(none));
    return none;
}
INLINE int no_stack(void) { return !OWN_STACK && the_sp < G.stack; }
/* Touches the guard with a plain load long before a vector store can reach it. The processor needs no such thing, but SDE
   dies of a fault in an EVEX store relative to rsp. So this is only where steps are counted, which all that need not end
   comes through: a load in every function was 0.4% of all instructions on Mathlib. The calls for the parts of a term in
   between have STACK_REACH bytes; what is deeper than that is still found by the guard, though not under SDE. */
#define STACK_REACH (1 << 18)
INLINE void probe_stack(void) {
#if defined(HC2_THREADS) && WIDE && OWN_STACK
    __asm__ volatile("testb %%al, -%c0(%%rsp)" :: "i"(STACK_REACH) : "cc");
#endif
}
/* Counts a step and looks at the stack. The address is that of the frame of whoever calls. */
#define ENTER() do { probe_stack(); if (unlikely(no_step())) return stop(S_STEPS); ENTER_PART(); } while (0)

/* Where each call is for a part of the term: that ends by itself, and beta steps and unfolding are counted. */
#define ENTER_PART() do { if (unlikely(no_stack())) return stop(S_STACK); } while (0)

/* Loads it at this place, or Clang keeps in a register what one instruction could test in memory. */
#define AGAIN(x) (*(const volatile __typeof__(x) *)&(x))

/* ---- Vectors. Frames can be read for 64 bytes from any place, and so can all records. */
static u32 order_of[256][8] __attribute__((aligned(32))); /* which words the bits choose, then the last of them again */
/* The same as bytes. The top bit of the last one is set for no word, which this cannot choose, and for more than four. */
static u8 row_of[256][8] __attribute__((aligned(64)));
#define NOT_FEW 0x80
static u32 spread_of[256][8] __attribute__((aligned(32))); /* the opposite */
static u32 low_words[17][16] __attribute__((aligned(64)));
#if WIDE
static u8 each_var[64] __attribute__((aligned(64))); /* i + 64 */
#endif

INLINE __m256i load8(const u32 *p) { return _mm256_loadu_si256((const __m256i *)p); }
/* The same from a table. */
INLINE __m256i gload8(const u32 GS *p) { return *(const __m256i_u GS *)p; }
INLINE void store8(u32 *p, __m256i v) { _mm256_storeu_si256((__m256i *)p, v); }

/* The values of the variables `m`, the lowest first, then zeros. At most 62; out has room for 80. */
INLINE u32 gather(u32 *out, const u32 *fr, u64 m) {
    u32 n = 0;
#if WIDE
    do {
        u32 k = (u16)m;
        _mm512_storeu_si512(out + n, _mm512_maskz_compress_epi32(k, _mm512_loadu_si512(fr)));
        n += __builtin_popcount(k);
        fr += 16;
        m >>= 16;
    } while (m);
#else
    do {
        u32 k = (u8)m;
        __m256i got = _mm256_permutevar8x32_epi32(load8(fr), _mm256_loadu_si256((__m256i *)order_of[k]));
        u32 c = __builtin_popcount(k);
        store8(out + n, _mm256_and_si256(got, _mm256_loadu_si256((__m256i *)low_words[c])));
        n += c;
        fr += 8;
        m >>= 8;
    } while (m);
#endif
    return n;
}

/* The opposite: puts them at their places, with zeros between. Writes whole groups. */
INLINE void spread(u32 *fr, const u32 GS *x, u64 m) {
#if WIDE
    do {
        u32 k = (u16)m;
        _mm512_storeu_si512(fr, _mm512_maskz_expand_epi32(k, *(const __m512i_u GS *)x));
        x += __builtin_popcount(k);
        fr += 16;
        m >>= 16;
    } while (m);
#else
    do {
        u32 k = (u8)m;
        /* The high bit of a place clears nothing here, so the absent ones are masked. */
        __m256i at = _mm256_loadu_si256((__m256i *)spread_of[k]);
        __m256i got = _mm256_permutevar8x32_epi32(gload8(x), at);
        store8(fr, _mm256_andnot_si256(_mm256_srai_epi32(at, 31), got));
        x += __builtin_popcount(k);
        fr += 8;
        m >>= 8;
    } while (m);
#endif
}

/* n words, in groups of 8: up to 7 more are read and written. */
/* Copies are short, so no call to memcpy may be made of such a loop. From a table there is no such call at all. */
#define LOOP(i) __asm__("" : "+r"(i))
INLINE void copy(u32 *to, const u32 *from, u32 n) { for (u32 i = 0; i < n; i += 8) { LOOP(i); store8(to + i, load8(from + i)); } }
INLINE void copy_args(u32 *to, const u32 GS *from, u32 n) { for (u32 i = 0; i < n; i += 8) { LOOP(i); store8(to + i, gload8(from + i)); } }

/* A new frame with those values, below all others. One more word can be put before it. */
INLINE u32 *new_frame(const u32 GS *x, u64 m) {
    u32 *fr = G.fsp - 64;
    if (m) spread(fr, x, m);
    return fr;
}

#ifndef HC2_THREADS
#define FRAME_LOW ((u32 *)FRAMES + 4096)
#else
#define FRAME_LOW (G.frame_low)
#endif
INLINE int frame_room(const u32 *fr) { return likely(fr > FRAME_LOW); }
/* The same for the frame of a term with these variables where nothing goes round: of all frames that are open, a
   function has only this one, of FRAME_MOST bytes or less, and it has FRAME_LEAST bytes or more of the stack:
   scripts/build_optimized.py looks that they have twice as many, as two of them may be made one. As the stack has at
   most a GB, all of them together stay within SPARE, whatever is above FRAME_LOW: all others look for room.
   wide_frame gives FRAME_LOW if there is none. */
#define FRAME_MOST (4 * (64 + 32 + 32 + 8))
#define FRAME_LEAST (FRAME_MOST / 16)
#define STACK_MOST (1ul << 30)
_Static_assert(SPARE == 0 || SPARE / FRAME_MOST >= STACK_MOST / FRAME_LEAST, "room for all frames");
INLINE int frame_fits(const u32 *fr, u64 m) { return (SPARE != 0 && likely(!(m & OVER))) || frame_room(fr); }

/* ---- Terms with a variable from 62 up, for which `info` has OVER and may name too many of the others. What
   they read is here, one bit for each variable: made once for a term, from its parts. After the bits are the
   numbers of the variables, the lowest first, of 16 bits each. */
typedef struct { u32 words, count; u64 bits[]; } Sup;
/* Before finish_exprs runs (during streaming), E_LET with <= 62 vars has bit 63 (ODD) set
   and bit 62 (MANY) clear; nodes with > 62 vars have BOTH bit 63 and bit 62 set. */
#ifdef HC2_THREADS
#define STREAM_ODD_LET(n, m) (S.streaming && (n)->tag == E_LET && !((m) & (1ull << 62)))
COLD u64 stream_info_over(const Expr *n, u64 m) { return STREAM_ODD_LET(n, m) ? (m & REST) : m; }
INLINE u64 stream_info(const Expr *n) { u64 m = n->info; return unlikely(m & OVER) ? stream_info_over(n, m) : m; }
#else
#define STREAM_ODD_LET(n, m) 0
INLINE u64 stream_info(const Expr *n) { return n->info; }
#endif

COLD void sup_join(u64 *to, u32 *words, u32 e, const Sup *s, u32 under) {
    u64 one = E(e)->info;
#ifdef HC2_THREADS
    if (!s && S.streaming) one &= REST;
#endif
    const u64 *b = s ? s->bits : &one;
    u32 n = s ? s->words : 1;
    for (u32 i = 0; i < n; i++) to[i] |= under ? b[i] >> 1 | (i + 1 < n ? b[i + 1] << 63 : 0) : b[i];
    if (n > *words) *words = n;
}
static PN __attribute__((noinline)) const Sup *support_new(u32 e);
INLINE const Sup *support(u32 e) {
    u32 known = *(const u32 *)(SUP_OF + e);
    return likely(known) ? (const Sup *)(SUPS + 8 * (u64)known) : support_new(e);
}
static PN __attribute__((noinline)) const Sup *support_new(u32 e) {
    u32 *known = (u32 *)(SUP_OF + e);
    if (unlikely(no_stack())) return (const Sup *)(u64)stop(S_STACK);
    const Expr *n = E(e);
    /* First the parts, each of which may write its own. */
    u32 f = e;
    if (n->tag == E_APP)
        do {
            u32 b = E(f)->b;
            if ((E(b)->info & OVER) && !STREAM_ODD_LET(E(b), E(b)->info)) support(b);
            f = E(f)->a;
        } while (E(f)->tag == E_APP && (E(f)->info & OVER) && !*(u32 *)(SUP_OF + f));
    u32 part[3] = {0}, k = 0;
    if (n->tag == E_APP) part[k++] = f;
    else if (n->tag == E_LAM || n->tag == E_PI) { part[k++] = n->b; part[k++] = n->c; }
    else if (n->tag == E_LET) { part[k++] = n->b; part[k++] = n->c; part[k++] = n->d; }
    else if (n->tag == E_PROJ) part[k++] = n->c;
    else if (n->tag != E_BVAR) return (const Sup *)(u64)stop(S_KIND);
    const Sup *of[3] = {0};
    for (u32 i = 0; i < k; i++) if ((E(part[i])->info & OVER) && !STREAM_ODD_LET(E(part[i]), E(part[i])->info)) of[i] = support(part[i]);
    if ((G.sup_top + 16 + MOST_VARS / 64 + MOST_VARS / 4) * 8 > SUPS_MAX) return (const Sup *)(u64)stop(S_ROOM);
    /* What is above sup_top was never written, so it is zero. */
    Sup *s = (Sup *)(SUPS + 8 * G.sup_top);
    u32 words = 1;
    if (n->tag == E_BVAR) {
        if (n->a >= MOST_VARS) return (const Sup *)(u64)stop(S_WIDE);
        words = n->a / 64 + 1;
        s->bits[n->a / 64] |= 1ull << n->a % 64;
    }
    if (n->tag == E_APP)
        for (u32 g = e; g != f; g = E(g)->a) { u32 b = E(g)->b; sup_join(s->bits, &words, b, (E(b)->info & OVER) && !STREAM_ODD_LET(E(b), E(b)->info) ? support(b) : 0, 0); }
    for (u32 i = 0; i < k; i++) sup_join(s->bits, &words, part[i], of[i], i + 1 == k && k > 1);
    while (words > 1 && !s->bits[words - 1]) words--;
    s->words = words;
    u16 *vars = (u16 *)(s->bits + words);
    k = 0;
    for (u32 i = 0; i < words; i++) {
        u64 b = s->bits[i];
#if WIDE
        /* Each is there with 64 added first, so that only the words after them are 0. These have to stay 0. */
        __m512i at = _mm512_maskz_compress_epi8(b, _mm512_load_si512(each_var)), base = _mm512_set1_epi16(64 * i - 64);
        __m512i v = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(at));
        u32 n = __builtin_popcountll(b);
        _mm512_storeu_si512(vars + k, _mm512_maskz_add_epi16(_mm512_test_epi16_mask(v, v), v, base));
        if (n > 32) {
            v = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(at, 1));
            _mm512_storeu_si512(vars + k + 32, _mm512_maskz_add_epi16(_mm512_test_epi16_mask(v, v), v, base));
        }
        k += n;
#else
        __m128i base = _mm_set1_epi16(64 * i);
        for (; b; b >>= 8, base = _mm_add_epi16(base, _mm_set1_epi16(8))) {
            __m256i at = _mm256_loadu_si256((const __m256i *)order_of[(u8)b]);
            _mm_storeu_si128((__m128i *)(vars + k), _mm_add_epi16(base, _mm_packus_epi32(_mm256_castsi256_si128(at), _mm256_extracti128_si256(at, 1))));
            k += __builtin_popcount((u8)b);
        }
        /* What is after them has to stay 0. */
        _mm_storeu_si128((__m128i *)(vars + k), _mm_setzero_si128());
#endif
    }
    s->count = k;
    *known = G.sup_top;
    G.sup_top += 1 + words + (k + 3) / 4;
    return s;
}
INLINE const u16 *vars_of(const Sup *s) { return (const u16 *)(s->bits + s->words); }
/* The values of n variables, at least one, then zeros up to a whole vector. */
INLINE void take_vars(u32 *out, const u32 *fr, const u16 *vars, u32 n) {
#if WIDE
    for (; n > 16; n -= 16, vars += 16, out += 16)
        _mm512_storeu_si512(out, _mm512_i32gather_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)vars)), fr, 4));
    __mmask16 some = 0xffffu >> (16 - n);
    _mm512_storeu_si512(out, _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), some, _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)vars)), fr, 4));
#else
    for (; n > 8; n -= 8, vars += 8, out += 8)
        store8(out, _mm256_i32gather_epi32((const int *)fr, _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)vars)), 4));
    store8(out, _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), (const int *)fr, _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)vars)), load8(low_words[n]), 4));
#endif
}
/* A frame for the body of a closure, with x where the body reads them: variable i of it is i - 1 here. Variable 0
   is not in x. If the body reads it, what is before x goes to the place before the frame, which is still to be written. */
COLD u32 *wide_frame(const u32 GS *x, u32 body) {
    if (STREAM_ODD_LET(E(body), E(body)->info)) return new_frame(x, (E(body)->info & REST) >> 1);
    const Sup *s = support(body);
    if (G.fsp - FRAME_LOW < 64l * s->words + 64) return FRAME_LOW;
    u32 *fr = G.fsp - 64 * s->words - 64;
#if !WIDE
    if (s->count > 13 * s->words) { /* so many that it is quicker to go through all places */
        x -= s->bits[0] & 1;
        const u8 *b = (const u8 *)s->bits, *end = b + 8 * s->words;
        for (u32 *p = fr - 1; b != end; b++, p += 8) {
            __m256i at = _mm256_loadu_si256((__m256i *)spread_of[*b]);
            store8(p, _mm256_andnot_si256(_mm256_srai_epi32(at, 31), _mm256_permutevar8x32_epi32(gload8(x), at)));
            x += __builtin_popcount(*b);
        }
        return fr;
    }
#endif
    for (u32 *p = fr, *end = fr + 64 * s->words; p != end; p += 64)
#if WIDE
        for (u32 i = 0; i < 64; i += 16) _mm512_storeu_si512(p + i, _mm512_setzero_si512());
#else
        for (u32 i = 0; i < 64; i += 8) store8(p + i, _mm256_setzero_si256());
#endif
    x -= s->bits[0] & 1;
    const u16 *vars = vars_of(s);
    u32 n = s->count;
#if WIDE
    for (; n > 16; n -= 16, vars += 16, x += 16)
        _mm512_i32scatter_epi32(fr - 1, _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)vars)), *(const __m512i_u GS *)x, 4);
    __mmask16 some = 0xffffu >> (16 - n);
    _mm512_mask_i32scatter_epi32(fr - 1, some, _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)vars)), *(const __m512i_u GS *)x, 4);
#else
    for (u64 i = 0; i < n; i++) { LOOP(i); fr[(int64_t)vars[i] - 1] = x[i]; }
#endif
    return fr;
}
INLINE u32 *open_frame(const Val GS *v, u32 body, u64 mb) { return unlikely(mb & OVER) ? wide_frame(v->x, body) : new_frame(v->x, mb >> 1); }
COLD u32 *wide_push(const u32 *fr, u32 x, u32 body) {
    if (STREAM_ODD_LET(E(body), E(body)->info)) {
        u64 r = (E(body)->info & REST) >> 1;
        u32 extent = r ? 64 - __builtin_clzll(r) : 0;
        u32 *base = G.fsp - 64;
        for (u32 i = 0; i < extent; i += 8) store8(base + i, load8(fr + i));
        base[-1] = x;
        return G.fsp = base - 1;
    }
    const Sup *s = support(body);
    if (G.fsp - FRAME_LOW < 64l * s->words + 64) return FRAME_LOW;
    u32 *to = G.fsp - 64 * s->words - 64;
    memcpy(to + 1, fr, 256 * s->words);
    *to = x;
    return G.fsp = to;
}

/* The frame `fr` with x before it. In place if nothing else lies there. `body` is what will be read, `m` its info. */
INLINE u32 *push(const u32 *fr, u32 x, u64 m, u32 body) {
    u32 *to;
    if (likely(G.fsp == fr)) to = (u32 *)fr - 1;
    else if (unlikely(m & OVER)) return wide_push(fr, x, body);
    else {
        u64 r = (m & REST) >> 1;
        u32 extent = r ? 64 - __builtin_clzll(r) : 0;
        u32 *base = G.fsp - 64;
        for (u32 i = 0; i < extent; i += 8) store8(base + i, load8(fr + i));
        to = base - 1;
    }
    *to = x;
    G.fsp = to;
    return to;
}

/* ---- Hashes. Three rounds of AES spread every bit of 32 bytes. */
INLINE __m128i seed(void) { return _mm_set_epi64x(0x243f6a8885a308d3ll, 0x13198a2e03707344ll); }
#if !WIDE
INLINE __m128i mix2(__m128i a, __m128i b) {
    __m128i x = _mm_aesenc_si128(a, b);
    x = _mm_aesenc_si128(x, seed());
    return _mm_aesenc_si128(x, x);
}
INLINE __m128i mix4(__m128i a, __m128i b, __m128i c, __m128i d) {
    return mix2(_mm_aesenc_si128(a, b), _mm_aesenc_si128(c, d));
}
#endif
INLINE __m128i lo128(__m256i v) { return _mm256_castsi256_si128(v); }
INLINE __m128i hi128(__m256i v) { return _mm256_extracti128_si256(v, 1); }

/* ---- Values */
#if WIDE
/* Of a value with n words, those of its first 64 bytes that make it what it is: not its flags, nor what is
   found out about it, nor what is after it. */
#define SAME_BYTES(n) (0xfffd | ((1ull << 4 * (n)) - 1) << 32)
static u64 same_bytes[9]; /* from 8 words on it is the same */
/* The head and the first 8 words, as they are in a new value. */
typedef __m512i Head; /* zeros after the first 16 bytes */
#define HEAD(x) _mm512_zextsi128_si512(x)
/* n is at most 8. */
INLINE int same_start(const Val GS *v, __m512i whole, u32 n, const Spine GS *s, int own) {
    return !_mm512_mask_cmpneq_epi8_mask(own ? SAME_OF(s) : same_bytes[n], whole, *(const __m512i_u GS *)v);
}
#endif
#if !WIDE
typedef __m128i Head;
#define HEAD(x) (x)
/* The same: all of the head but the flags, and n words, at most 8. */
INLINE int same_start(const Val GS *v, __m128i head, __m256i first, u32 n, const Spine GS *s, int own) {
    const __m128i all = _mm_set_epi32(-1, -1, -1, (int)0xffff00ff);
    return likely(_mm256_testz_si256(_mm256_xor_si256(gload8(v->x), first), own ? *(const __m256i_u *)((const char *)low_words + s->low) : load8(low_words[n])))
        && likely(_mm_testz_si128(_mm_xor_si128(*(const __m128i_u GS *)v, head), all));
}
#endif
/* Heads, each made by an instruction that clears the rest of the register: Clang does not know that of its own, and would
   clear it once more. From its first 8 bytes, with zeros after them; from the first two words; and from two halves. */
#if WIDE && defined(__AVX512F__)
#define HEAD_BY(code, ...) ({ Head r_; __asm__(code : "=v"(r_) : __VA_ARGS__); r_; })
INLINE Head head_low(u64 x) { return HEAD_BY("vmovq %1, %x0", "r"(x)); }
INLINE Head head_pair(__m128i first, u32 a) { return HEAD_BY("vpinsrd $1, %2, %1, %x0", "v"(first), "r"(a)); }
INLINE Head head_halves(__m128i lo, __m128i hi) { return HEAD_BY("vpunpcklqdq %2, %1, %x0", "v"(lo), "v"(hi)); }
#else /* the emulation for tests has no such registers */
INLINE Head head_low(u64 x) { return HEAD(_mm_cvtsi64_si128(x)); }
INLINE Head head_pair(__m128i first, u32 a) {
    __m128i r;
    __asm__("vpinsrd $1, %2, %1, %0" : "=x"(r) : "x"(first), "r"(a)); /* see term_and_lv */
    return HEAD(r);
}
INLINE Head head_halves(__m128i lo, __m128i hi) { return HEAD(_mm_unpacklo_epi64(lo, hi)); }
#endif
INLINE Head head_words(u8 tag, u16 n, u32 a, u32 b, u32 c) {
    u64 lo = (u64)a << 32 | (u32)n << 16 | tag, hi = (u64)c << 32 | b;
    if (__builtin_constant_p(hi) && !hi) return head_low(lo);
    return head_halves(_mm_cvtsi64_si128(lo), _mm_cvtsi64_si128(hi));
}
#if WIDE
/* The lowest n bits. */
#define BITS_(n) (1u << (n)) - 1
static const u16 first_bits[17] = { BITS_(0), BITS_(1), BITS_(2), BITS_(3), BITS_(4), BITS_(5), BITS_(6), BITS_(7), BITS_(8), BITS_(9),
    BITS_(10), BITS_(11), BITS_(12), BITS_(13), BITS_(14), BITS_(15), BITS_(16) };
#endif
/* The id of the new value at `to` goes to the place `at` of the table. */
#ifdef HC2_THREADS
/* Another worker has taken the place. If what it put there, or into a place after it, is the same value, that is the one. */
COLD u32 intern_raced(u64 at, u32 made, u32 n) {
    const Val GS *mine = V(made);
    for (;;) {
        u32 id = *(const volatile u32 GS *)&ISTAB[at];
        if (!id) {
            if (tab_take(at, 0, made)) return made;
            continue;
        }
        const Val GS *v = V(id);
        if (v->tag == mine->tag && v->n == mine->n && v->a == mine->a && v->b == mine->b && v->c == mine->c) {
            u32 i = 0;
            while (i < n && v->x[i] == mine->x[i]) i++;
            if (i == n) return id;
        }
        at = (at + 1) & G.tab_mask;
    }
}
#define PUT_ID(at, none, to, n) ({ u32 made_ = (to) >> 3; likely(tab_take(at, none, made_)) ? made_ : intern_raced(at, made_, n); })
/* The table is large enough for all that has room, so they are only counted for measurements. */
#ifdef HC2_REPORT
#define ONE_VALUE_MORE() (G.nvals++)
#else
#define ONE_VALUE_MORE() ((void)0)
#endif
#else
#define PUT_ID(at, none, to, n) (ISTAB[at] = (to) >> 3)
#define ONE_VALUE_MORE() (G.nvals++)
#endif
/* The one value with this head and these words. x has zeros up to a multiple of 8, at least 8. */
#if !WIDE
NOINLINE u32 (intern_wide)(Head head, const u32 *x, u32 n) { /* for more than 8 */
    __m256i first = load8(x);
    __m128i h = _mm_aesenc_si128(_mm_aesenc_si128(head, lo128(first)), hi128(first)); h = _mm_aesenc_si128(h, seed());
    for (u32 i = 8; unlikely(i < n); i += 8) h = mix4(h, lo128(load8(x + i)), hi128(load8(x + i)), seed());
    u32 hash = _mm_cvtsi128_si32(h);
    u64 at = hash & G.tab_mask;
    for (;; at = (at + 1) & G.tab_mask) {
        u32 id = ISTAB[at];
        if (!id) break;
        const Val GS *v = V(id);
        if (!same_start(v, head, first, 8, 0, 0)) continue;
        {
            u32 i = 8;
            for (; unlikely(i < n); i += 8) {
                __m256i d = _mm256_xor_si256(gload8(v->x + i), load8(x + i));
                if (n - i < 8) d = _mm256_and_si256(d, _mm256_loadu_si256((const __m256i *)low_words[n - i]));
                if (!_mm256_testz_si256(d, d)) break;
            }
            if (i < n) continue;
        }
        return id;
    }
    u64 to = G.top, after = to + VAL_BYTES(n);
    if (likely(after <= G.vals_end)) G.top = after;
    else if (!(to = vals_more(n))) return stop(S_ROOM);
    ONE_VALUE_MORE();
    Val GS *v = (Val GS *)OFF(to);
    *(__m128i_u GS *)v = head;
    /* The words after the first 16 bytes are zero: what is above `top` was never written, but for up to
       32 bytes of zeros. */
    *(__m256i_u GS *)v->x = first;
    for (u32 i = 8; unlikely(i < n); i += 8) { LOOP(i); *(__m256i_u GS *)(v->x + i) = load8(x + i); }
    return PUT_ID(at, 0, to, n);
}
#endif
/* The same for many words, in larger steps. With AVX-512 it is for all values of more than 8 words. Otherwise it is
   for lists and numbers alone, and for all of those: it has another hash than `intern`, so no value may come from both. */
NOINLINE u32 (intern_many)(Head head, const u32 *x, u32 n) {
    __m256i first = load8(x);
#if WIDE
    __m512i whole = _mm512_inserti64x4(head, first, 1), w = whole;
    u32 last = (n - 9) & ~15u; /* where the last 16 begin or fewer, after the first 8 */
    __mmask16 some = first_bits[(n - 9 & 15) + 1];
    x += 8;
    __m512i end = _mm512_maskz_loadu_epi32(some, x + last);
    for (u32 i = 0; unlikely(i < last); i += 16) w = _mm512_aesenc_epi128(w, _mm512_loadu_si512(x + i));
    w = _mm512_aesenc_epi128(w, end);
    __m256i f = _mm256_aesenc_epi128(_mm512_castsi512_si256(w), _mm512_extracti64x4_epi64(w, 1));
    __m128i h = _mm_aesenc_si128(_mm_aesenc_si128(lo128(f), hi128(f)), seed());
    h = _mm_aesenc_si128(h, h);
#else
    __m128i a = _mm_aesenc_si128(head, lo128(first)), b = _mm_aesenc_si128(head, hi128(first)), c = seed(), d = c;
    u64 k = 8;
    for (; unlikely(k + 16 <= n); k += 16) {
        a = _mm_aesenc_si128(a, _mm_loadu_si128((const __m128i *)(x + k)));
        b = _mm_aesenc_si128(b, _mm_loadu_si128((const __m128i *)(x + k + 4)));
        c = _mm_aesenc_si128(c, _mm_loadu_si128((const __m128i *)(x + k + 8)));
        d = _mm_aesenc_si128(d, _mm_loadu_si128((const __m128i *)(x + k + 12)));
    }
    for (; k < n; k += 8) {
        a = _mm_aesenc_si128(a, _mm_loadu_si128((const __m128i *)(x + k)));
        b = _mm_aesenc_si128(b, _mm_loadu_si128((const __m128i *)(x + k + 4)));
    }
    __m128i h = _mm_aesenc_si128(mix4(a, b, c, d), seed());
#endif
    u32 hash = _mm_cvtsi128_si32(h);
    u64 at = hash & G.tab_mask;
    for (;; at = (at + 1) & G.tab_mask) {
        u32 id = ISTAB[at];
        if (!id) break;
        const Val GS *v = V(id);
#if WIDE
        if (unlikely(!same_start(v, whole, 8, 0, 0))) continue;
        const u32 GS *y = v->x + 8;
        __m512i d = _mm512_maskz_xor_epi32(some, end, *(const __m512i_u GS *)(y + last));
        for (u32 i = 0; unlikely(i < last); i += 16) d = _mm512_ternarylogic_epi32(d, _mm512_loadu_si512(x + i), *(const __m512i_u GS *)(y + i), 0xf6); /* d | (x ^ y) */
        if (likely(!_mm512_test_epi32_mask(d, d))) return id;
#else
        if (unlikely(!same_start(v, head, first, n < 8 ? n : 8, 0, 0))) continue;
        __m256i d = _mm256_setzero_si256();
        u64 i = 8;
        for (; unlikely(i + 16 <= n); i += 16)
            d = _mm256_or_si256(d, _mm256_or_si256(_mm256_xor_si256(gload8(v->x + i), load8(x + i)), _mm256_xor_si256(gload8(v->x + i + 8), load8(x + i + 8))));
        for (; i < n; i += 8) {
            __m256i e = _mm256_xor_si256(gload8(v->x + i), load8(x + i));
            if (n - i < 8) e = _mm256_and_si256(e, _mm256_loadu_si256((const __m256i *)low_words[n - i]));
            d = _mm256_or_si256(d, e);
        }
        if (likely(_mm256_testz_si256(d, d))) return id;
#endif
    }
    u64 to = G.top, after = to + VAL_BYTES(n);
    if (likely(after <= G.vals_end)) G.top = after;
    else if (!(to = vals_more(n))) return stop(S_ROOM);
    ONE_VALUE_MORE();
    Val GS *v = (Val GS *)OFF(to);
#if WIDE
    /* What is above `top` was never written, but for up to 60 bytes of zeros. */
    *(__m512i_u GS *)v = whole;
    for (u64 i = 0; unlikely(i < last); i += 16) { LOOP(i); *(__m512i_u GS *)(v->x + 8 + i) = _mm512_loadu_si512(x + i); }
    *(__m512i_u GS *)(v->x + 8 + last) = end;
#else
    *(__m128i_u GS *)v = head;
    for (u64 i = 0; i < n; i += 8) { LOOP(i); *(__m256i_u GS *)(v->x + i) = load8(x + i); }
#endif
    return PUT_ID(at, 0, to, n);
}
#if WIDE
#undef intern_wide
#define intern_wide intern_many
#endif
/* What a value of up to 8 words takes: one load for the three instructions of VAL_BYTES. */
static const u64 few_bytes[9] = { VAL_BYTES(0), VAL_BYTES(1), VAL_BYTES(2), VAL_BYTES(3), VAL_BYTES(4), VAL_BYTES(5), VAL_BYTES(6), VAL_BYTES(7), VAL_BYTES(8) };
/* Of up to 8 words, with zeros after them. */
/* `again`: whoever calls asks for it in another way after a 0, which says here that there is no room. */
/* `own`: s is the record that it is of. That has n, which is then loaded only for a new value. */
INLINE u32 intern_few(Head head, __m256i first, u32 n, int again, const Spine GS *s, int own) {
#if WIDE
    __m512i whole = _mm512_inserti64x4(head, first, 1);
    /* The head goes with words 0 to 3 through two rounds more, and words 4 to 7 through one: the four bytes that the last
       round takes for the bits below have seen all of them. */
    __m256i both = _mm256_aesenc_epi128(first, _mm512_castsi512_si256(whole));
    __m128i h = _mm_aesenc_si128(lo128(both), hi128(both));
    h = _mm_aesenc_si128(h, h);
#else
    __m128i h = _mm_aesenc_si128(_mm_aesenc_si128(head, lo128(first)), hi128(first)); h = _mm_aesenc_si128(h, seed());
    h = _mm_aesenc_si128(h, h); /* without this one, words 4 to 7 would reach few of the bits taken */
#endif
    u32 hash = _mm_cvtsi128_si32(h);
    u64 at = hash & (u32)G.tab_mask;
    u64 id;
    for (;; at = (at + 1) & *(const volatile u64 *)&G.tab_mask) {
        id = ISTAB[at];
        __asm__("" : "+r"(id)); /* or Clang makes 32 bits of it and extends those once more */
#ifdef HC2_THREADS
        int none; /* so that Clang does not know that it is 0 afterwards, and makes no other 0 for tab_take */
        __asm__("testl %k1, %k1" : "=@ccz"(none) : "r"(id));
        if (none) break;
#else
        if (!id) break;
#endif
#if WIDE
        if (likely(same_start(V(id), whole, n, s, own))) return id;
#else
        if (likely(same_start(V(id), head, first, n, s, own))) return id;
#endif
    }
    u64 to = G.top, after = to + (own ? s->bytes : __builtin_constant_p(n) ? VAL_BYTES(n) : few_bytes[n]);
    if (likely(after <= G.vals_end)) G.top = after;
    else if (!(to = vals_more(own ? s->n : n))) return again ? 0 : own ? stop_last(S_ROOM) : stop(S_ROOM);
    ONE_VALUE_MORE();
#if WIDE
    *(__m512i_u GS *)OFF(to) = whole; /* zeros between the two, see above */
#else
    *(__m128i_u GS *)OFF(to) = head;
    *(__m256i_u GS *)OFF(to + 32) = first;
#endif
    return PUT_ID(at, id, to, (own ? s->n : n)); /* the number is only looked at if another worker was faster */
}
/* Nearly all have up to 8 words. */
INLINE u32 (intern)(Head head, const u32 *x, u32 n) {
    if (unlikely(n > 8)) return intern_wide(head, x, n);
    return intern_few(head, load8(x), n, 0, 0, 0);
}
static const u32 no_words[16] __attribute__((aligned(64)));
#if WIDE
#define intern_long intern
#else
#define intern_long intern_many
#endif
INLINE u32 (mk)(u8 tag, u32 a, u32 b, u32 c) { return intern(head_words(tag, 0, a, b, c), no_words, 0); }
INLINE u32 (mk_app)(u32 f, const u32 *x, u32 n) { return intern(head_words(V_APP, n, f, 0, 0), x, n); }
/* Some proof of the proposition ty. */
INLINE u32 mk_proof(u32 ty) { u32 x = mk(V_PROOF, ty, 0, 0); V(x)->ty = ty; return x; }
/* Field idx of s, which does not give it up. What a proof has as a field is a proof: proj_type sees to that. */
INLINE u32 mk_proj(u32 ind, u32 idx, u32 s) { return s == ERASED ? s : mk(V_PROJ, ind, idx, s); }
static PN u32 (one_way_up)(u32 f, const u32 *x, u32 n);
#define one_way_up(...) SURE((one_way_up)(__VA_ARGS__))
INLINE u32 (made_of)(u32 f, const u32 *x, u32 n, u64 proofs);
#define made_of(...) SURE((made_of)(__VA_ARGS__))
INLINE u32 (mk_nat)(u64 x) { return mk(V_NAT, x, x >> 32, 0); }
NOINLINE u32 mk_list(const u32 *x, u32 n) { return n ? intern_long(head_words(V_LIST, n, 0, 0, 0), x, n) : 0; }

/* Room for arguments on the C stack: `intern` reads and gather writes a little past the end. */
#define MOST_ARGS 255
#define BUF (MOST_ARGS + 1 + 80)

/* Declaration d with n universes. */
NOINLINE u32 (mk_const)(u32 d, const u32 *us, u32 n) {
    if (d >= G.visible) return stop(S_VISIBLE);
    /* Whoever reads the constant relies on this. */
    if (G.env.decls[d].nparams_u != n) return stop(S_LEVEL);
    if (n > MOST_ARGS / 2) return stop(S_WIDE);
    u32 buf[MOST_ARGS];
    if (likely(n <= 8)) _mm256_storeu_si256((__m256i *)buf, _mm256_and_si256(load8(us), _mm256_loadu_si256((const __m256i *)low_words[n])));
    else { memcpy(buf, us, 4 * n); memset(buf + n, 0, 32); }
    return intern(head_words(V_CONST, n, d, 0, 0), buf, n);
}

/* ---- Numbers above 64 bits. As a value a number has one
   form only: the words end with one that is not zero, and up to 64 bits it is in a and b. So equal numbers have
   equal ids, which nat_op and the comparison count on. It has 3 in n, and in a how many words there are. What is larger
   is a stop. */
INLINE u64 small(const Val GS *v) { return (u64)v->b << 32 | v->a; }
INLINE int is_zero(const Val GS *v) { return !(v->n | v->a | v->b); }
/* A number that is only read. */
typedef struct { u32 n; const u32 *w; } Arg;
INLINE Arg arg(const Num *x) { return (Arg){x->n, x->w}; }
#if WIDE
typedef __m512i Lane;
INLINE Lane lanes(const u32 *p) { return _mm512_loadu_si512(p); }
INLINE void put_lanes(u32 *p, Lane v) { _mm512_storeu_si512(p, v); }
INLINE Lane all_lanes(u32 v) { return _mm512_set1_epi32(v); }
INLINE int same_lanes(Lane a, Lane b) { return !_mm512_cmpneq_epi32_mask(a, b); }
#else
typedef __m256i Lane;
INLINE Lane lanes(const u32 *p) { return load8(p); }
INLINE void put_lanes(u32 *p, Lane v) { store8(p, v); }
INLINE Lane all_lanes(u32 v) { return _mm256_set1_epi32(v); }
INLINE int same_lanes(Lane a, Lane b) { Lane d = _mm256_xor_si256(a, b); return _mm256_testz_si256(d, d); }
#endif
COLD u32 num_top(const u32 *w, u32 n) { /* how many words there are up to the last that is not 0 */
    if (n && w[n - 1]) return n;
    while (n >= LANES && same_lanes(lanes(w + n - LANES), all_lanes(0))) n -= LANES;
    while (n && !w[n - 1]) n--;
    return n;
}
COLD void num_trim(Num *x) { x->n = num_top(x->w, x->n); }
/* From word i on, as long as x has `old` there, `new` goes to r. Gives where that ends. */
COLD u32 num_run(u32 *r, const u32 *x, u32 i, u32 n, u32 old, u32 new) {
    for (; i + LANES <= n && same_lanes(lanes(x + i), all_lanes(old)); i += LANES) put_lanes(r + i, all_lanes(new));
    for (; i < n && x[i] == old; i++) r[i] = new;
    return i;
}
COLD u32 num_some(const u32 *x, u32 n) { /* how many words are not 0 */
    u32 i = 0, k = 0;
    for (; i + LANES <= n; i += LANES) {
        LOOP(i);
#if WIDE
        k += __builtin_popcount(_mm512_test_epi32_mask(lanes(x + i), lanes(x + i)));
#else
        k += 8 - __builtin_popcount(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(lanes(x + i), all_lanes(0)))));
#endif
    }
    for (; i < n; i++) { LOOP(i); k += x[i] != 0; }
    return k;
}
COLD u32 num_zeros(const u32 *x, u32 n) { /* how many words at the bottom are 0 */
    u32 i = 0;
    while (i + LANES <= n && same_lanes(lanes(x + i), all_lanes(0))) i += LANES;
    while (i < n && !x[i]) i++;
    return i;
}
COLD u32 (mk_num)(Num *x) {
    num_trim(x);
    if (x->n <= 2) return mk_nat((x->n > 1 ? (u64)x->w[1] << 32 : 0) | (x->n ? x->w[0] : 0));
    if (x->n > MOST_LIMBS) return stop(S_WIDE);
    memset(x->w + x->n, 0, 32);
    G.steps -= x->n >> 8;
    /* vals_end takes a value for 32 bytes, so that the hash table does not fill up. The words of this one are extra. */
#ifdef HC2_THREADS /* there the bytes are counted */
    return intern_long(head_words(V_NAT, 3, x->n, 0, 0), x->w, x->n);
#else
    u64 top = G.top, end = G.vals_end, more = end + (4 * x->n & ~31u);
    G.vals_end = more < VALS_AT + VALS_MAX - 4096 ? more : VALS_AT + VALS_MAX - 4096;
    u32 id = intern_long(head_words(V_NAT, 3, x->n, 0, 0), x->w, x->n);
    if (G.top == top) G.vals_end = end;
    return id;
#endif
}
/* The words of a number up to 64 bits go to `few`. */
COLD Arg num_of(u32 *few, u32 id) {
    const Val GS *v = V(id);
    if (v->n) { G.steps -= v->a >> 8; return (Arg){v->a, FLAT(v->x)}; }
    few[0] = v->a;
    few[1] = v->b;
    return (Arg){few[1] ? 2 : few[0] != 0, few};
}
COLD void num_copy(Num *r, const Arg *x) { r->n = x->n; memcpy(r->w, x->w, 4 * x->n); }
COLD int num_cmp(const Arg *x, const Arg *y) { /* both without zeros at the top */
    if (x->n != y->n) return x->n < y->n ? -1 : 1;
    u32 i = x->n;
    while (i >= LANES && same_lanes(lanes(x->w + i - LANES), lanes(y->w + i - LANES))) i -= LANES;
    while (i-- > 0) if (x->w[i] != y->w[i]) return x->w[i] < y->w[i] ? -1 : 1;
    return 0;
}
INLINE u64 two_words(const u32 *w) { u64 t; memcpy(&t, w, 8); return t; }
INLINE void put_words(u32 *w, u64 v) { memcpy(w, &v, 8); }
/* These give 0 if the result has too many words. The result may not be an argument. */
#define ADD2(op, i) do { unsigned long long t; c = op(c, two_words(x->w + (i)), two_words(y->w + (i)), &t); put_words(r->w + (i), t); } while (0)
COLD int num_add(Num *r, const Arg *x, const Arg *y) {
    if (x->n < y->n) { const Arg *t = x; x = y; y = t; }
    u32 i = 0;
    unsigned char c = 0;
    for (; i + 8 <= y->n; i += 8) { ADD2(_addcarry_u64, i); ADD2(_addcarry_u64, i + 2); ADD2(_addcarry_u64, i + 4); ADD2(_addcarry_u64, i + 6); }
    for (; i + 2 <= y->n; i += 2) ADD2(_addcarry_u64, i);
    if (i < y->n) { u64 t = (u64)x->w[i] + y->w[i] + c; r->w[i++] = t; c = t >> 32; }
    if (c) {
        i = num_run(r->w, x->w, i, x->n, ~0u, 0);
        if (i < x->n) { r->w[i] = x->w[i] + 1; i++; c = 0; }
    }
    memcpy(r->w + i, x->w + i, 4 * (x->n - i));
    r->n = x->n;
    if (c) r->w[r->n++] = 1;
    return r->n <= MOST_LIMBS;
}
COLD void num_sub(Num *r, const Arg *x, const Arg *y) { /* x >= y */
    u32 i = 0;
    unsigned char c = 0;
    for (; i + 8 <= y->n; i += 8) { ADD2(_subborrow_u64, i); ADD2(_subborrow_u64, i + 2); ADD2(_subborrow_u64, i + 4); ADD2(_subborrow_u64, i + 6); }
    for (; i + 2 <= y->n; i += 2) ADD2(_subborrow_u64, i);
    if (i < y->n) { u64 t = (u64)x->w[i] - y->w[i] - c; r->w[i++] = t; c = t >> 32 & 1; }
    if (c) {
        i = num_run(r->w, x->w, i, x->n, 0, ~0u);
        if (i < x->n) { r->w[i] = x->w[i] - 1; i++; }
    }
    memcpy(r->w + i, x->w + i, 4 * (x->n - i));
    r->n = x->n;
    num_trim(r);
}
/* Two words at 2 i of n, where the last one may be missing. */
INLINE u64 limb(const u32 *w, u32 n, u32 i) { return 2 * i + 2 <= n ? two_words(w + 2 * i) : w[2 * i]; }
COLD int num_mul(Num *r, const Arg *x, const Arg *y) {
    r->n = 0;
    if (!x->n || !y->n) return 1;
    if (x->n + y->n > MOST_LIMBS + 1) return 0; /* it has one word less at the least */
    /* Powers of two are the largest ones, so the words at the bottom that are 0 are left out, and so are the pairs of
       them above that, of the number that has more. */
    u32 low = num_zeros(x->w, x->n), more = num_zeros(y->w, y->n);
    Arg a = {x->n - low, x->w + low}, b = {y->n - more, y->w + more};
    u32 some = num_some(a.w, a.n), others = num_some(b.w, b.n);
    if ((u64)some * b.n > (u64)others * a.n) { Arg t = a; a = b; b = t; some = others; }
    low += more;
    u32 rows = (a.n + 1) / 2, full = b.n / 2, odd = b.n & 1;
    if ((G.steps -= (u64)some * b.n >> 8) < 0) return 0;
    memset(r->w, 0, 4 * low);
    u32 *to = r->w + low;
    memset(to, 0, 8 * (full + odd));
    for (u32 i = 0; i < rows; i++, to += 2) {
        unsigned long long f = limb(a.w, a.n, i), c = 0;
        if (f) {
            /* One pair of words: f times that of b, what is there and c, which together are less than 2^128. */
#define ROW(j, w) do { unsigned long long h, l = _mulx_u64(f, w, &h); unsigned char up = _addcarry_u64(0, l, c, &l); _addcarry_u64(up, h, 0, &h); \
                up = _addcarry_u64(0, l, two_words(to + 2 * (j)), &l); _addcarry_u64(up, h, 0, &c); put_words(to + 2 * (j), l); } while (0)
            u32 j = 0;
            for (; j + 4 <= full; j += 4) { ROW(j, two_words(b.w + 2 * j)); ROW(j + 1, two_words(b.w + 2 * j + 2)); ROW(j + 2, two_words(b.w + 2 * j + 4)); ROW(j + 3, two_words(b.w + 2 * j + 6)); }
            for (; j < full; j++) ROW(j, two_words(b.w + 2 * j));
            if (odd) ROW(j, b.w[2 * j]);
        }
        put_words(to + 2 * (full + odd), c);
    }
    r->n = low + 2 * (rows + full + odd);
    num_trim(r);
    return r->n <= MOST_LIMBS;
}
COLD u32 num_bits(const Arg *x) { return x->n ? 32 * x->n - __builtin_clz(x->w[x->n - 1]) : 0; }
COLD int num_shl(Num *r, const Arg *x, u64 k) {
    r->n = 0;
    if (!x->n) return 1;
    if (k >= 32 * MOST_LIMBS || num_bits(x) + k > 32 * MOST_LIMBS) return 0;
    u32 up = k / 32, by = k % 32, i = 1, n = x->n;
    memset(r->w, 0, 4 * up);
    u32 *to = r->w + up;
    to[0] = x->w[0] << by;
    __m128i left = _mm_cvtsi32_si128(by), right = _mm_cvtsi32_si128(32 - by); /* by 32 it is 0 */
    for (; i + 8 <= n; i += 8) store8(to + i, _mm256_or_si256(_mm256_sll_epi32(load8(x->w + i), left), _mm256_srl_epi32(load8(x->w + i - 1), right)));
    for (; i < n; i++) to[i] = ((u64)x->w[i] << 32 | x->w[i - 1]) << by >> 32;
    to[n] = (u64)x->w[n - 1] << by >> 32;
    r->n = up + n + 1;
    num_trim(r);
    return 1;
}
COLD void num_shr(Num *r, const Arg *x, u64 k) {
    r->n = 0;
    if (k >= num_bits(x)) return;
    u32 down = k / 32, by = k % 32;
    r->n = x->n - down;
    for (u32 i = 0; i < r->n; i++) r->w[i] = ((i + down + 1 < x->n ? (u64)x->w[i + down + 1] << 32 : 0) | x->w[i + down]) >> by;
    num_trim(r);
}
/* x = q y + r with r < y, for y > 0: word by word from the top, each estimated from the first two words of a y
   whose top bit is set, then put right. The result is checked, so that a mistake here can only be a stop. */
COLD int num_div(Num *q, Num *r, const Arg *x, const Arg *y) {
    q->n = 0;
    num_copy(r, x);
    if (num_cmp(x, y) < 0) return 1;
    if ((G.steps -= (u64)(x->n - y->n + 1) * y->n >> 8) < 0) return 0;
    if (y->n == 1) {
        u64 c = 0;
        q->n = x->n;
        for (u32 i = x->n; i-- > 0;) { c = c << 32 | x->w[i]; q->w[i] = c / y->w[0]; c %= y->w[0]; }
        r->n = 1;
        r->w[0] = c;
        num_trim(r);
    } else {
        u32 by = __builtin_clz(y->w[y->n - 1]), n = y->n, m = x->n - n;
        u32 *v = BIG.parts[0], *u = BIG.parts[1];
        for (u32 i = 0; i < n; i++) v[i] = ((u64)y->w[i] << 32 | (i ? y->w[i - 1] : 0)) << by >> 32;
        for (u32 i = 0; i <= x->n; i++) u[i] = ((i < x->n ? (u64)x->w[i] << 32 : 0) | (i ? x->w[i - 1] : 0)) << by >> 32;
        q->n = m + 1;
        for (u32 j = m + 1; j-- > 0;) {
            u64 top = (u64)u[j + n] << 32 | u[j + n - 1], d = top / v[n - 1], e = top % v[n - 1];
            while (d >> 32 || d * v[n - 2] > (e << 32 | u[j + n - 2])) { d--; e += v[n - 1]; if (e >> 32) break; }
            u64 c = 0, b = 0;
            for (u32 i = 0; i < n; i++) {
                c += d * v[i];
                b = (u64)u[i + j] - (u32)c - b;
                u[i + j] = b;
                b = b >> 32 & 1;
                c >>= 32;
            }
            b = (u64)u[j + n] - c - b;
            u[j + n] = b;
            if (b >> 32 & 1) { /* one too many */
                d--;
                c = 0;
                for (u32 i = 0; i < n; i++) { c += (u64)u[i + j] + v[i]; u[i + j] = c; c >>= 32; }
                u[j + n] += c;
            }
            q->w[j] = d;
        }
        r->n = n;
        for (u32 i = 0; i < n; i++) r->w[i] = ((u64)u[i + 1] << 32 | u[i]) >> by;
        num_trim(r);
    }
    num_trim(q);
    Num *p = &BIG.nums[0], *s = &BIG.nums[1];
    Arg qa = arg(q), ra = arg(r), pa, sa;
    if (num_cmp(&ra, y) >= 0 || !num_mul(p, &qa, y)) return 0;
    pa = arg(p);
    if (!num_add(s, &pa, &ra)) return 0;
    sa = arg(s);
    return !num_cmp(&sa, x);
}
/* op as in nat_op, for literals that nat_op cannot do in 64 bits. */
COLD u32 (big_op)(u32 op, u32 a, u32 b) {
    Num *r = &BIG.nums[2], *t = &BIG.nums[3], *u = &BIG.nums[4], *v = &BIG.nums[5]; /* nothing below calls this again */
    u32 few[2][2];
    Arg xa = num_of(few[0], a), ya = num_of(few[1], b), *x = &xa, *y = &ya;
    if (G.steps < 0) return stop(S_STEPS);
    int less = num_cmp(x, y) < 0;
    u64 k = y->n > 2 ? ~0ull : small(V(b)); /* for a count: too much for anything but 0 and 1 */
    r->n = 0;
    switch (op) {
    case 1: if (!num_add(r, x, y)) return stop(S_WIDE); break;
    case 2: if (!less) num_sub(r, x, y); break;
    case 3: if (!num_mul(r, x, y)) return stop(S_WIDE); break;
    case 4: if (y->n && !num_div(r, t, x, y)) return stop(S_WIDE); break;
    case 5: if (!y->n) return a; if (!num_div(t, r, x, y)) return stop(S_WIDE); break;
    case 6:
        while (y->n) {
            if (no_step()) return stop(S_STEPS);
            if (!num_div(t, r, x, y)) return stop(S_WIDE);
            num_copy(u, y);
            xa = arg(u);
            ya = arg(r);
            num_copy(v, y);
            ya = arg(v);
        }
        num_copy(r, x);
        break;
    case 8: return mk_const(less || a == b ? G.env.btrue : G.env.bfalse, no_words, 0);
    case 9: r->n = x->n < y->n ? x->n : y->n; for (u32 i = 0; i < r->n; i++) r->w[i] = x->w[i] & y->w[i]; break;
    case 10: case 11:
        r->n = x->n > y->n ? x->n : y->n;
        for (u32 i = 0; i < r->n; i++) {
            u32 p = i < x->n ? x->w[i] : 0, q = i < y->n ? y->w[i] : 0;
            r->w[i] = op == 10 ? p | q : p ^ q;
        }
        break;
    case 12: if (!num_shl(r, x, k)) return stop(S_WIDE); break;
    case 13: num_shr(r, x, k); break;
    case 14:
        r->n = r->w[0] = 1;
        if (!k) break;
        if (x->n == 0 || (x->n == 1 && x->w[0] == 1)) return a;
        if (k >= 32 * MOST_LIMBS) return stop(S_WIDE);
        if (!(x->w[x->n - 1] & (x->w[x->n - 1] - 1)) && num_zeros(x->w, x->n) == x->n - 1) { /* a power of two */
            Arg one = arg(r);
            if (!num_shl(t, &one, (num_bits(x) - 1) * k)) return stop(S_WIDE);
            return mk_num(t);
        }
        for (Arg s;; k >>= 1) {
            if (k & 1) { s = arg(r); if (!num_mul(t, &s, x)) return stop(S_WIDE); s = arg(t); num_copy(r, &s); }
            if (k == 1) break;
            if (!num_mul(t, x, x)) return stop(S_WIDE);
            s = arg(t);
            num_copy(u, &s);
            xa = arg(u);
        }
        break;
    default: return NONE;
    }
    return mk_num(r);
}
INLINE u32 (nat_succ)(u32 id) {
    u64 k = small(V(id));
    return likely(!V(id)->n && k + 1) ? mk_nat(k + 1) : big_op(1, id, mk_nat(1));
}
/* Of a literal that is not 0. */
INLINE u32 (nat_pred)(u32 id) { return likely(!V(id)->n) ? mk_nat(small(V(id)) - 1) : big_op(2, id, mk_nat(1)); }
COLD u32 (big_literal)(u32 i) {
    if (i >= G.env.nbigs) return stop(S_KIND);
#ifdef HC2_THREADS
    const u32 *base = S.streaming ? S.st_big_data : G.env.bigs;
#else
    const u32 *base = G.env.bigs;
#endif
    const u32 *p = base + G.env.bigs[i];
    Num *x = &BIG.nums[6];
    if (*p > MOST_LIMBS) return stop(S_WIDE);
    x->n = *p;
    memcpy(x->w, p + 1, 4 * x->n);
    return mk_num(x);
}

/* An application may have more arguments than MOST_ARGS, but not more than MOST_LONG. */
COLD u32 (join_long)(u32 f, const u32 *x, u32 n) {
    u32 *buf = BIG.long_app;
    const Val GS *v = V(f);
    u32 k = 0;
    if (v->tag == V_APP) { k = v->n; f = v->a; }
    if (k + n > MOST_LONG) return stop(S_WIDE);
    copy_args(buf, v->x, k);
    copy(buf + k, x, n);
    store8(buf + k + n, _mm256_setzero_si256());
    return mk_app(f, buf, k + n);
}
/* How the value of an application to n arguments begins. */
#define APP_(n) (n) << 16 | V_APP
static const u32 app_first[17] = { APP_(0), APP_(1), APP_(2), APP_(3), APP_(4), APP_(5), APP_(6), APP_(7), APP_(8), APP_(9), APP_(10),
    APP_(11), APP_(12), APP_(13), APP_(14), APP_(15), APP_(16) };
/* The application f to more values, which go to its head: never a beta step. */
NOINLINE u32 (join)(u32 f, const u32 *x, u32 n) {
    const Val GS *v = V(f);
    u32 buf[BUF], k = v->n;
#if WIDE
    if (likely(k + n <= 16)) {
        __mmask16 all = first_bits[k + n], old = first_bits[k];
        __m512i w = _mm512_maskz_mov_epi32(old, *(const __m512i_u GS *)v->x);
        w = _mm512_mask_expandloadu_epi32(w, _kandn_mask16(old, all), x);
        f = v->a;
        Head head = head_pair(_mm_cvtsi32_si128(app_first[k + n]), f);
        if (likely(k + n <= 8) && likely(AGAIN(V(f)->flags) & F_USUAL)) return intern_few(head, _mm512_castsi512_si256(w), k + n, 0, 0, 0);
        _mm512_storeu_si512(buf, w);
        return likely(AGAIN(V(f)->flags) & F_USUAL) ? intern_wide(head, buf, k + n) : one_way_up(f, buf, k + n);
    }
#endif
    if (unlikely(k + n > MOST_ARGS)) return join_long(f, x, n);
    f = v->a;
    copy_args(buf, v->x, k);
    copy(buf + k, x, n);
    store8(buf + k + n, _mm256_setzero_si256());
    return likely(V(f)->flags & F_USUAL) ? mk_app(f, buf, k + n) : one_way_up(f, buf, k + n);
}
/* The same for a head that is no application. */
NOINLINE u32 (join_bare)(u32 f, const u32 *x, u32 n) {
    u32 buf[BUF];
    if (unlikely(n > MOST_ARGS)) return join_long(f, x, n);
    copy(buf, x, n);
    store8(buf + n, _mm256_setzero_si256());
    return likely(V(f)->flags & F_USUAL) ? mk_app(f, buf, n) : one_way_up(f, buf, n);
}

/* ---- Universes. A level is max(c, a1 + k1, .., an + kn) with sorted atoms, each a parameter p or an
   imax(l, p). Every step below is an identity, so levels with one id are equal for all parameters. The
   canonical form drops c if some ki >= c, and p + k next to imax(l, p) + j for k <= j. */
typedef struct { u32 c, n; struct { u32 atom, k; } at[]; } Lv;
#define L(id) ((Lv *)(LEVELS + 8 * (u64)(id)))
#define MOST_ATOMS 64
#define L0 1u /* level 0; ids are places in units of 8 bytes */

INLINE int lv_same(const Lv *a, const Lv *b) {
    for (u32 i = 0; i < a->n; i++) if (((const u64 *)a->at)[i] != ((const u64 *)b->at)[i]) return 0;
    return 1;
}
NOINLINE u32 (lv_intern)(const Lv *l) {
    u64 h = l->c * 0x9e3779b97f4a7c15ull ^ l->n;
    for (u32 i = 0; i < l->n; i++) h = (h ^ ((u64)l->at[i].atom << 32 | l->at[i].k)) * 0xff51afd7ed558ccdull, h ^= h >> 32;
    u32 at = (h ^ h >> 29) & G.lv_mask;
    for (; G.lv_tab[at]; at = (at + 1) & G.lv_mask) {
        const Lv *o = L(G.lv_tab[at]);
        if (o->c == l->c && o->n == l->n && lv_same(o, l)) return G.lv_tab[at];
    }
    u64 size = 8 + 8 * (u64)l->n;
#ifdef HC2_THREADS
    shared_lock();
    for (u32 known; (known = *(const volatile u32 *)&G.lv_tab[at]); at = (at + 1) & G.lv_mask) {
        const Lv *o = L(known);
        if (o->c == l->c && o->n == l->n && lv_same(o, l)) { shared_unlock(); return known; }
    }
    if (S.lv_top + size > LEVELS_MAX || (S.nlv + 1) * 2 > G.lv_mask) { shared_unlock(); S.full = 1; return stop(S_ROOM); }
    memcpy((char *)LEVELS + S.lv_top, l, size);
    u32 id = S.lv_top >> 3;
    S.nlv++;
    S.lv_top += size;
    __atomic_store_n(&G.lv_tab[at], id, __ATOMIC_RELEASE);
    shared_unlock();
    return id;
#else
    if (G.lv_top + size > LEVELS_MAX || ++G.nlv * 2 > G.lv_mask) return stop(S_ROOM);
    memcpy((char *)LEVELS + G.lv_top, l, size);
    u32 id = G.lv_top >> 3;
    G.lv_top += size;
    return G.lv_tab[at] = id;
#endif
}
/* Atom 2p is parameter p; atom 2i + 1 is number i of `atoms`: level << 32 | parameter. */
#define ATOM_MASK 0xffffu
NOINLINE u32 (lv_atom)(u32 l, u32 p) {
    u64 key = (u64)l << 32 | p;
    u32 at = (key * 0x9e3779b97f4a7c15ull >> 40) & ATOM_MASK;
    for (; G.atom_tab[at]; at = (at + 1) & ATOM_MASK)
        if (G.atoms[G.atom_tab[at]] == key) return G.atom_tab[at] * 2 + 1;
#ifdef HC2_THREADS
    shared_lock();
    for (u32 known; (known = *(const volatile u32 *)&G.atom_tab[at]); at = (at + 1) & ATOM_MASK)
        if (G.atoms[known] == key) { shared_unlock(); return known * 2 + 1; }
    if (S.natoms > ATOM_MASK / 2) { shared_unlock(); S.full = 1; return stop(S_ROOM); }
    u32 id = S.natoms + 1;
    G.atoms[id] = key;
    S.natoms = id;
    __atomic_store_n(&G.atom_tab[at], id, __ATOMIC_RELEASE);
    shared_unlock();
    return id * 2 + 1;
#else
    if (G.natoms > ATOM_MASK / 2) return stop(S_ROOM);
    G.atoms[++G.natoms] = key;
    G.atom_tab[at] = G.natoms;
    return G.natoms * 2 + 1;
#endif
}
typedef union { Lv l; u32 room[2 + 2 * (2 * MOST_ATOMS + 2)]; } LvBuf;
/* l < m, or not known. Each is a constant or an atom and a number. */
static int lv_below(u32 l, u32 m) {
    const Lv *a = L(l), *b = L(m);
    if (l == m) return 0;
    if (!a->n) return a->c <= (b->n ? b->at[0].k : b->c);
    return b->n && a->at[0].atom == b->at[0].atom && a->at[0].k <= b->at[0].k;
}
NOINLINE u32 (lv_one)(u32 atom, u32 k);
NOINLINE u32 (lv_max)(u32 x, u32 y) {
    if (x == y) return x;
    const Lv *a = L(x), *b = L(y);
    LvBuf t;
    Lv *r = &t.l;
    u32 i = 0, j = 0, n = 0, most = 0, odd = 0;
    u64 key = (u64)x << 32 | y;
    Known OWN_GS *at = LV_PAIR(key);
    if (at->key == key) return at->val;
    while (i < a->n || j < b->n) {
        if (n >= 2 * MOST_ATOMS) return stop(S_LEVEL);
        if (j == b->n || (i < a->n && a->at[i].atom < b->at[j].atom)) r->at[n] = a->at[i++];
        else if (i == a->n || b->at[j].atom < a->at[i].atom) r->at[n] = b->at[j++];
        else { r->at[n].atom = a->at[i].atom; r->at[n].k = a->at[i].k > b->at[j].k ? a->at[i].k : b->at[j].k; i++; j++; }
        if (r->at[n].k > most) most = r->at[n].k;
        odd |= r->at[n].atom;
        n++;
    }
    r->c = a->c > b->c ? a->c : b->c;
    /* imax(l, p) + k is no more than p + k if the others are never less than l + k when p is 1 or more. And
       imax(p + m, p) + k is no more than p + m + k, which is as good if the others are never less than m + k. */
    for (i = 0; i < n && odd & 1; i++) {
        if (!(r->at[i].atom & 1)) continue;
        u32 p = (u32)G.atoms[r->at[i].atom >> 1], k = r->at[i].k, atom = NONE;
        const Lv *l = L(G.atoms[r->at[i].atom >> 1] >> 32);
        u32 c = l->c + k;
        if (l->n) { atom = l->at[0].atom; c = l->at[0].k + k; }
        int less = !l->n && c <= r->c;
        for (j = 0; j < n && !less; j++)
            less = j != i && (l->n ? r->at[j].atom == atom && c <= r->at[j].k : c <= r->at[j].k + (r->at[j].atom == 2 * p));
        if (!less && atom == 2 * p) {
            less = c <= r->c;
            for (j = 0; j < n && !less; j++) less = j != i && c <= r->at[j].k;
            k = c;
        }
        if (!less) continue;
        for (n--; i < n; i++) r->at[i] = r->at[i + 1];
        r->n = n;
        for (most = i = 0; i < n; i++) if (r->at[i].k > most) most = r->at[i].k;
        if (n && r->c <= most) r->c = 0;
        u32 id = lv_intern(r);
        id = lv_max(id, lv_one(2 * p, k));
        at->key = key; at->val = id;
        return id;
    }
    /* imax(l, p) + j >= p + j */
    u32 kept = odd & 1 ? 0 : n;
    for (i = kept; i < n; i++) {
        int drop = 0;
        if (r->at[i].atom & 1)
            /* imax(l, p) + k <= imax(m, p) + j if k <= j and l <= m, both of which are one constant or one atom */
            for (j = 0; j < n && !drop; j++)
                drop = j != i && r->at[j].atom & 1 && (u32)G.atoms[r->at[j].atom >> 1] == (u32)G.atoms[r->at[i].atom >> 1]
                    && r->at[i].k <= r->at[j].k && lv_below(G.atoms[r->at[i].atom >> 1] >> 32, G.atoms[r->at[j].atom >> 1] >> 32);
        else
            for (j = 0; j < n && !drop; j++)
                drop = (r->at[j].atom & 1) && (u32)G.atoms[r->at[j].atom >> 1] == r->at[i].atom >> 1 && r->at[i].k <= r->at[j].k;
        if (!drop) r->at[kept++] = r->at[i];
    }
    r->n = kept;
    if (kept && r->c <= most) r->c = 0;
    if (kept > MOST_ATOMS) return stop(S_LEVEL);
    u32 id = lv_intern(r);
    at->key = key; at->val = id;
    return id;
}
NOINLINE u32 lv_const(u32 c) { Lv l = {c, 0}; return lv_intern(&l); }
NOINLINE u32 (lv_one)(u32 atom, u32 k) { LvBuf t; t.l.c = 0; t.l.n = 1; t.l.at[0].atom = atom; t.l.at[0].k = k; return lv_intern(&t.l); }
NOINLINE u32 (lv_param)(u32 p) { return p >> 31 ? stop(S_LEVEL) : lv_one(2 * p, 0); }
NOINLINE u32 (lv_succ)(u32 x) {
    const Lv *a = L(x);
    LvBuf t;
    if (a->c >= 1u << 30) return stop(S_LEVEL);
    t.l.n = a->n;
    /* With atoms, a constant of 0 stands for "none above them": it must stay out. */
    t.l.c = a->n && !a->c ? 0 : a->c + 1;
    for (u32 i = 0; i < a->n; i++) {
        t.l.at[i] = a->at[i];
        if (++t.l.at[i].k >= 1u << 30) return stop(S_LEVEL);
    }
    return lv_intern(&t.l);
}
static PN int lv_nonzero(u32 x) {
    const Lv *a = L(x);
    if (a->c) return 1;
    for (u32 i = 0; i < a->n; i++) if (a->at[i].k) return 1;
    return 0;
}
/* imax(x, p) for a parameter p: 0 if p is, and max(x, p) if not. It goes through a max in x. */
NOINLINE u32 (lv_imax_param)(u32 x, u32 p) {
    u32 r = lv_param(p);
    const Lv *a = L(x);
    u32 n = a->n, c = a->c;
    if (c >= 2) r = lv_max(r, lv_one(lv_atom(lv_const(c), p), 0));
    for (u32 i = 0; i < n; i++) {
        u32 atom = a->at[i].atom, k = a->at[i].k; /* levels never move */
        if (atom == 2 * p && !k) continue;
        if (atom & 1 && (u32)G.atoms[atom >> 1] == p && k < 64) {
            /* imax(l, p) + k is max(l, p) + k where it matters. */
            u32 l = G.atoms[atom >> 1] >> 32, q = k ? lv_param(p) : L0;
            for (u32 j = 0; j < k; j++) { l = lv_succ(l); q = lv_succ(q); }
            r = lv_max(r, lv_imax_param(l, p));
            if (k) r = lv_max(r, lv_one(lv_atom(q, p), 0));
            continue;
        }
        r = lv_max(r, lv_one(lv_atom(lv_one(atom, k), p), 0));
    }
    return r;
}
NOINLINE u32 (lv_imax)(u32 x, u32 y) {
    if (y == L0) return L0;
    if (lv_nonzero(y)) return lv_max(x, y);
    u64 key = KEY_IMAX | (u64)x << 32 | y;
    Known OWN_GS *at = LV_PAIR(key);
    if (at->key == key) return at->val;
    const Lv *b = L(y);
    u32 r = L0;
    for (u32 i = 0; i < b->n; i++) {
        u32 atom = b->at[i].atom, p = atom & 1 ? (u32)G.atoms[atom >> 1] : atom >> 1;
        /* imax(x, imax(l, p)) = max(imax(x, p), imax(l, p)) */
        r = lv_max(r, lv_imax_param(x, p));
        if (atom & 1) r = lv_max(r, lv_one(atom, 0));
    }
    at->key = key; at->val = r;
    return r;
}
/* In `lv_closed`: the level of one without parameters, or for a parameter its name with this bit, or 0. */
#define BARE_PARAM 0x80000000u
/* Level `l` of the file, with the universes of the list `lv`: names, then as many levels. */
static PN u32 (level)(u32 l, u32 lv);
INLINE u32 (lv_find)(u32 name, u32 lv) {
    const Val GS *v = V(lv);
    u32 half = v->n / 2;
    for (u32 i = 0; i < half; i++) if (v->x[i] == name) return v->x[half + i];
    return stop(S_LEVEL);
}
NOINLINE u32 (level_new)(u32 l, u32 lv) {
    Level n = G.env.levels[l];
    ENTER();
    switch (n.tag) {
    case 0: return L0;
    case 1: return lv_succ(level(n.a, lv));
    case 2: { u32 a = level(n.a, lv); return a ? lv_max(a, level(n.b, lv)) : 0; }
    case 3: { u32 a = level(n.a, lv); return a ? lv_imax(a, level(n.b, lv)) : 0; }
    }
    return stop(S_LEVEL);
}
static PN u32 (level)(u32 l, u32 lv) {
    if (l >= G.env.nlevels) return stop(S_LEVEL);
    u32 known = G.lv_closed[l];
    if (known && !(known & BARE_PARAM)) return known;
    if (G.env.levels[l].tag == 4 && lv) {
        u32 name = G.env.levels[l].a;
        if (likely(!(name & BARE_PARAM))) G.lv_closed[l] = name | BARE_PARAM;
        return lv_find(name, lv);
    }
    if (!G.env.levels[l].has_param) return G.lv_closed[l] = level_new(l, 0);
    u64 key = (u64)l << 32 | lv;
    Known OWN_GS *at = LV_MEMO(key);
    if (at->key == key && at->val) return at->val;
    u32 r = level_new(l, lv);
    if (r) { at->key = key; at->val = r; }
    return r;
}
NOINLINE u32 lv_list(Val GS *k);
/* The universes of a constant as a list: first the names of its declaration, then the levels. */
INLINE u32 decl_lv(Val GS *k) {
    return !k->n ? 0 : likely(k->core) ? k->core : lv_list(k);
}
NOINLINE u32 lv_list(Val GS *k) {
    u32 n = k->n;
    u32 buf[BUF];
    memcpy(buf, G.env.params + G.env.decls[k->a].params, 4 * n);
    copy_args(buf + n, k->x, n);
    store8(buf + 2 * n, _mm256_setzero_si256());
    return k->core = mk_list(buf, 2 * n);
}

/* The bytes tag and shared at once, for a term that is a part of one other. The second would be 0xfc if it was none of any,
   and 0xff if it was one of several. Whoever says that wrongly makes this slower, or ask tables for nothing, and not wrong. */
#define ONCE(tag) (0xfe00 | (tag))
/* Parts of the term `e`, and whether it is an application that is a part of one other. Clang computes the address
   first, or loads what it compares, where one instruction with the number of the term does it. Terms never change. */
#ifdef HC2_EXPRS
#define TERM_AT "%c[at](,%q[e],8)"
#define TERM_IN(field) [e] "r"(e), [at] "i"(HC2_EXPRS + offsetof(Expr, field))
INLINE u64 app_fn(u64 e) { u64 x; __asm__("movl " TERM_AT ", %k[x]" : [x] "=r"(x) : TERM_IN(a)); return x; }
INLINE u32 app_arg(u64 e) { u32 x; __asm__("movl " TERM_AT ", %[x]" : [x] "=r"(x) : TERM_IN(b)); return x; }
INLINE int app_once(u64 e) { int is; __asm__("cmpw %[word], " TERM_AT : "=@cce"(is) : [word] "i"((int16_t)ONCE(E_APP)), TERM_IN(tag)); return is; }
#else
INLINE u64 app_fn(u64 e) { return E(e)->a; }
INLINE u32 app_arg(u64 e) { return E(e)->b; }
INLINE int app_once(u64 e) { u16 w; memcpy(&w, &E(e)->tag, 2); return w == ONCE(E_APP); }
#endif

#ifdef HC2_ASSERT
/* That no value among those that the variables `m` of the term name is 0, which stands for an argument that nothing
   should read. In a build without this it is 1, or a value. */
static void all_there(const u32 *fr, u64 m, u32 term);
#else
#define all_there(fr, m, term) ((void)0)
#endif
/* ---- The memo table */
#define BUT_LAST_2 _mm256_set_epi32(0, 0, -1, -1, -1, -1, -1, -1)
/* With several workers each has its tables of lines, where a new line takes the place of the old one as it does
   with one thread. They have values alone. The type of a term, and its value if that was made with it, is for all: in one table
   whose places name records. Whoever finds a type writes a whole record, in a part of the memory for them that only this worker
   fills, and then puts its number in the place, over the one that is there. No record is changed after that. So the
   place names one record or another, and each has a key and what is true of it: whoever compares the key with
   that of the one record whose number was read has all of it. What no place names any more stays until all is
   forgotten. An empty place names the record 0, whose key nothing has: see shared_clear. */
#ifdef HC2_THREADS
#define RECORD(T, id) ((const T GS *)OFF(NO_RECORD_AT + (u64)(id) * 8))
#define PLACE_AT(table, i) ((u32 GS *)OFF((table) + (u64)(i)))
#define RECORD_OF(T, table, i) RECORD(T, __atomic_load_n(PLACE_AT(table, i), __ATOMIC_ACQUIRE))
/* A worker's own line has a value, see keep_val and keep: an empty one has the key of the term 0 under nothing, and that is a
   leaf, as it has no term before it: a file with a term before its parts has no tables, see compute_free_vars. So whoever finds
   the key has the value. */
#define OWN_VAL(v) SURE(v)
/* What a `find` that asked for the type gives of the record r, which has the key. */
#define FOUND(r) do { \
    if (both == 1) s->val = (r)->val; \
    s->ty = SURE((r)->ty); /* see keep_with */ \
    return 1; \
} while (0)
#else
#define OWN_VAL(v) (v) /* or 0 where only the type is known */
#endif
#if WIDE
/* The whole vector is the key: its last two words are 0, so nothing has to be left out when it is compared. What is known for a key
   is in a table of its own, or after it in a record. `at` is 8 times the number of the line; with several workers it is that
   only after a `find` for the value alone, else what `keep` or `keep_ty` takes the place from. */
typedef struct { __m512i key; u64 at; u32 val, ty; } Slot;
typedef struct { u32 key[16]; Facts facts; } Record;
#ifdef HC2_THREADS
#define LINES_OF u64 own_ = G.own /* loaded once for what comes after it */
#define KEY_OF(i) ((__m512i_u *)(own_ + (u64)MEMO_AT + (i) * 8))
#define FACTS_OF(i) ((Facts *)(own_ + (u64)FACTS_AT + (i)))
#else
#define LINES_OF ((void)0)
#define KEY_OF(i) ((__m512i_u GS *)OFF(MEMO_AT + (i) * 8))
#define FACTS_OF(i) ((Facts GS *)OFF(FACTS_AT + (i)))
#endif
#else
typedef struct { __m256i key, more; u64 at; int few; u32 val, ty; } Slot; /* few: the line is a small one, and `at` is in that table */
#define AT4(i) ((Memo4 OWN_GS *)OWN_AT(MEMO4_AT + (i)))
#define AT(i) ((Memo OWN_GS *)OWN_AT(MEMO_AT + (i)))
#endif

/* More than 12 values: the number of their list is the key. A list keeps its number while it is in its place, and
   a number is given again only when no key has it any more, see hc2_clear. So under one number are only lists that
   agree in all words they have, up to zeros. How many words there are is known from the term in the key.
   Each worker has lists of its own, and the records that all read have such keys too. Yet no worker finds that of another: a
   number goes to one worker alone, see lists_more, until all is forgotten, and then no record and no list is left, see hc2_clear. */
INLINE u32 next_list(void) {
#ifdef HC2_THREADS
    if (unlikely(G.last_list == G.list_end) && !lists_more()) return stop(S_ROOM);
#else
    if (unlikely(G.last_list == ~0u)) return stop(S_ROOM);
#endif
    return ++G.last_list;
}
#if WIDE
/* The place of a list with these first words, all of them in `w`. */
INLINE List *list_at(__m512i w) {
    __m256i f = _mm256_aesenc_epi128(_mm512_castsi512_si256(w), _mm512_extracti64x4_epi64(w, 1));
    __m128i h = _mm_aesenc_si128(lo128(f), hi128(f));
    h = _mm_aesenc_si128(h, h);
    h = _mm_aesenc_si128(h, h);
    return &BIG.lists[_mm_cvtsi128_si32(h) & (sizeof BIG.lists / sizeof *BIG.lists - 1)];
}
/* 13 to 16 values. */
INLINE u32 short_list(__m512i w) {
    List *l = list_at(w);
    u32 known = l->id;
    if (likely(!_mm512_cmpneq_epi32_mask(w, *(const __m512i *)l->v)) && likely(known)) return known;
    if (unlikely(!(known = next_list()))) return 0;
    *(__m512i *)l->v = w; /* all that is compared above */
    return l->id = known;
}
#endif
NOINLINE u32 many_key(const u32 *fr, u64 m) {
    u32 buf[96];
    u32 n = gather(buf, fr, m);
#if WIDE
    _mm512_storeu_si512(buf + n, _mm512_setzero_si512());
    __m512i w = _mm512_loadu_si512(buf);
    for (u32 i = 16; i < n; i += 16) w = _mm512_aesenc_epi128(w, _mm512_loadu_si512(buf + i));
    List *l = list_at(w);
    /* The last word of the place is its number, and a term has at most 62 variables. */
    u32 known = l->id;
    buf[63] = known;
    __m512i d = _mm512_setzero_si512();
    for (u32 i = 0; i < n; i += 16) d = _mm512_ternarylogic_epi32(d, _mm512_loadu_si512(buf + i), *(const __m512i *)(l->v + i), 0xf6); /* d | (x ^ y) */
    if (likely(!_mm512_test_epi32_mask(d, d) && known)) return known;
#else
    store8(buf + n, _mm256_setzero_si256());
    __m128i h = seed();
    for (u32 i = 0; i < n; i += 8) h = _mm_aesenc_si128(_mm_aesenc_si128(h, lo128(load8(buf + i))), hi128(load8(buf + i)));
    h = _mm_aesenc_si128(h, h);
    h = _mm_aesenc_si128(h, h);
    List *l = &BIG.lists[_mm_cvtsi128_si32(h) & (sizeof BIG.lists / sizeof *BIG.lists - 1)];
    __m256i d = _mm256_setzero_si256();
    for (u32 i = 0; i < n; i += 8) d = _mm256_or_si256(d, _mm256_xor_si256(load8(l->v + i), load8(buf + i)));
    /* The last word of the place is its number. A term has at most 62 variables. */
    if (unlikely(n > 56)) d = _mm256_set1_epi32(!!memcmp(l->v, buf, 4 * n));
    if (likely(_mm256_testz_si256(d, d) && l->id)) return l->id;
#endif
    u32 id = next_list();
    if (unlikely(!id)) return 0;
#if WIDE
    for (u32 i = 0; i < n; i += 16) _mm512_store_si512(l->v + i, _mm512_loadu_si512(buf + i)); /* all that is compared above */
#else
    copy(l->v, buf, n);
#endif
    return l->id = id;
}

/* The same for a term with OVER: its values as a list of the engine, or as several, each of which begins with the
   one before. So one number means the same values, as the term says how many there are. */
COLD u32 wide_key(const u32 *fr, u32 term) {
    const Sup *s = support(term);
    u32 buf[BUF];
    buf[0] = 0;
    const u16 *vars = vars_of(s);
    u32 left = s->count;
    for (; unlikely(left > 247); left -= 247, vars += 247) {
        take_vars(buf + 1, fr, vars, 247);
        store8(buf + 248, _mm256_setzero_si256());
        if (!(buf[0] = mk_list(buf, 248))) return 0;
    }
    take_vars(buf + 1, fr, vars, left);
    store8(buf + 1 + left, _mm256_setzero_si256());
    return mk_list(buf, 1 + left);
}

#if WIDE
/* The values of the variables w, of which there are at most 16, all among 32: those of the second half go after those of the first. */
INLINE __m512i two_groups(const u32 *fr, u32 w) {
    __m512i first = _mm512_maskz_compress_epi32((__mmask16)w, _mm512_loadu_si512(fr)), second = _mm512_maskz_compress_epi32((__mmask16)(w >> 16), _mm512_loadu_si512(fr + 16));
    return _mm512_mask_expand_epi32(first, (__mmask16)(0xffffu << __builtin_popcount((u16)w)), second);
}
/* The key for the rare sets of variables: some that are far, or more than 12. */
NOINLINE __m512i far_key(const u32 *fr, u64 m, u32 term) {
    if (unlikely(m & OVER)) return _mm512_maskz_mov_epi32(1, _mm512_castsi128_si512(_mm_cvtsi32_si128(wide_key(fr, term))));
    u32 all = __builtin_popcountll(m);
    if (unlikely(all > 16)) return _mm512_maskz_mov_epi32(1, _mm512_castsi128_si512(_mm_cvtsi32_si128(many_key(fr, m))));
    u32 low = __builtin_ctzll(m);
    m >>= low;
    fr += low;
    __m512i k = _mm512_maskz_compress_epi32((u16)m, _mm512_loadu_si512(fr));
    /* The next groups go after what is there. */
    for (u32 c = __builtin_popcount((u16)m); m >>= 16; c += __builtin_popcount((u16)m)) {
        fr += 16;
        k = _mm512_mask_expand_epi32(k, 0xffffu << c, _mm512_maskz_compress_epi32((u16)m, _mm512_loadu_si512(fr)));
    }
    if (all > 12) return _mm512_maskz_mov_epi32(1, _mm512_castsi128_si512(_mm_cvtsi32_si128(short_list(k))));
    return k;
}
#endif
#if !WIDE
/* The first 12 words of the key for the rare sets of variables: some that are far, or more than 12. The words are as
   `find` has them for a copy whose variables are near. */
NOINLINE void far_key(u32 *buf, const u32 *fr, u64 m, u32 term) {
    if (likely(!(m & OVER) && __builtin_popcountll(m) <= 12)) {
        u32 k = 0;
        do { /* those near the first one that is left. After the last group its last value is there again. */
            u32 low = __builtin_ctzll(m);
            m >>= low;
            fr += low;
            store8(buf + k, _mm256_permutevar8x32_epi32(load8(fr), load8(order_of[(u8)m])));
            k += __builtin_popcount((u8)m);
            fr += 8;
            m >>= 8;
        } while (m);
        _mm_storeu_si128((__m128i *)(buf + (k > 8 ? k : 8)), _mm_setzero_si128());
        return;
    }
    store8(buf + 4, _mm256_setzero_si256());
    store8(buf, _mm256_zextsi128_si256(_mm_cvtsi32_si128(m & OVER ? wide_key(fr, term) : many_key(fr, m))));
}
#endif
#if WIDE
/* Words 12 and 13 of the key. As instructions, because Clang makes four of _mm_insert_epi32 here. The term comes from
   memory, so it takes no register. */
INLINE __m128i lv_and_term(u32 lv, const u32 *term) {
    __m128i r;
    __asm__("vmovd %1, %0\n\tvpinsrd $1, %2, %0, %0" : "=&x"(r) : "r"(lv), "m"(*term));
    return r;
}
/* The lowest 16 variables. */
INLINE __mmask16 low_vars(const Expr *n) {
#ifdef __AVX512F__
    __mmask16 k;
    __asm__("kmovw %1, %0" : "=k"(k) : "m"(*(const u16 *)&n->info)); /* or Clang takes them out of the register that is compared */
    return k;
#else /* the emulation for tests has no such registers */
    return n->info;
#endif
}
#else
INLINE __m256i row(u64 m) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)row_of[m])); }
/* As an instruction, because Clang makes four of _mm_insert_epi32 here. */
INLINE __m128i term_and_lv(u32 term, u32 lv) {
    __m128i r;
    __asm__("vpinsrd $1, %2, %1, %0" : "=x"(r) : "x"(_mm_cvtsi32_si128(term)), "r"(lv));
    return r;
}
#endif
#ifdef HC2_ASSERT
static void all_there(const u32 *fr, u64 m, u32 term) {
    if (m & OVER) {
        const Sup *s = support(term);
        for (u32 i = 0; s && i < s->count; i++) if (!fr[vars_of(s)[i]]) __builtin_trap();
    } else for (; m; m &= m - 1) if (!fr[__builtin_ctzll(m)]) __builtin_trap();
}
#endif
/* Where the line for this key is, whose last two words are 0. */
#if WIDE
INLINE u32 line_hash(__m512i k) {
    __m256i lo = _mm512_castsi512_si256(k), hi = _mm512_extracti64x4_epi64(k, 1);
    __m256i t = _mm256_aesenc_epi128(lo, hi);
    /* The half with the term goes through one round more: it differs in a few bits only. */
    __m128i h = _mm_aesenc_si128(hi128(t), lo128(t));
    return _mm_cvtsi128_si32(_mm_aesenc_si128(h, h));
}
#else
/* w: both halves of the second vector of the key, one with the values and one with the term. */
INLINE u32 line_hash(__m256i a, __m128i w) {
    __m128i h = _mm_aesenc_si128(_mm_aesenc_si128(lo128(a), hi128(a)), w);
    h = _mm_aesenc_si128(h, h);
    return _mm_cvtsi128_si32(_mm_aesenc_si128(h, h));
}
INLINE u32 short_hash(__m128i v, __m128i t) {
    __m128i h = _mm_aesenc_si128(v, t);
    h = _mm_aesenc_si128(h, h);
    return _mm_cvtsi128_si32(_mm_aesenc_si128(h, h));
}
#endif
/* Looking up `n` for these values. `term` is where the id of its first copy is, or that of n itself for a LET.
   1 if it is there, with `val` and `ty`, of which one may be 0; 0 if not. `both`: 0 for the value alone, 1 for both, 2 for
   the type alone. The universes are part of the key for every term, also for one that has none: to leave them out there
   costs more at each lookup than the few values that it finds again. */
INLINE int find(Slot *s, const Expr *n, const u32 *term, const u32 *fr, u32 lv, int both) {
    u64 m = n->info;
    COUNT(0, 1);
    all_there(fr, m, *term);
#if WIDE
    __m512i k;
    if (unlikely(m >= 4096)) {
        /* So that nothing of this is done before it is known to be needed. */
        m = *(const volatile u64 *)&n->info; /* again, or it is kept for this in a register */
        if (STREAM_ODD_LET(n, m)) {
            m &= REST;
            if (m < 4096) {
                k = _mm512_maskz_compress_epi32((__mmask16)m, _mm512_loadu_si512(fr));
                goto have;
            }
        }
        int far = m >= 65536;
        if (!far) { __asm__("" : "+r"(m)); far = __builtin_popcountll(m) > 12; }
        else {
            /* Most often they are near each other: 16 words have all of them. With OVER the shift keeps the sign, and that is too much. */
            u64 low = __builtin_ctzll(m), w = (u64)((int64_t)m >> low);
            if (likely(w < 65536)) {
                __asm__("" : "+r"(w));
                if (likely(__builtin_popcountll(w) <= 12)) {
                    k = _mm512_maskz_compress_epi32((__mmask16)w, _mm512_loadu_si512(fr + low));
                    goto have;
                }
            } else if (likely(w >> 32 == 0) && likely(__builtin_popcountll(w) <= 12)) {
                k = two_groups(fr + low, w);
                goto have;
            }
        }
        if (far) {
            k = far_key(fr, m, *term);
            goto have;
        }
    }
    k = _mm512_maskz_compress_epi32(low_vars(n), _mm512_loadu_si512(fr));
have:
    k = _mm512_inserti32x4(k, lv_and_term(lv, term), 3);
    u32 hash = line_hash(k);
    s->key = k;
#ifdef HC2_THREADS
    if (both) {
        u64 i = hash & G.memo_mask;
        s->at = both == 1 ? hash : i;
        const Record GS *r = RECORD_OF(Record, MEMO_AT, i);
        if (likely(!_mm512_cmpneq_epi32_mask(*(const __m512i_u GS *)r, k))) FOUND(&r->facts);
        return 0;
    }
    u64 i = hash & G.own_mask;
#else
    u64 i = hash & G.memo_mask;
#endif
    s->at = i;
    LINES_OF;
    if (likely(!_mm512_cmpneq_epi32_mask(*KEY_OF(i), k))) {
        if (both != 2) s->val = OWN_VAL(FACTS_OF(i)->val);
        if (both) s->ty = FACTS_OF(i)->ty;
        return 1;
    }
#else
    __m128i t = term_and_lv(*term, lv), v, w = t;
    __m256i a, b;
    /* Compact, for copies of a term read the same values at other places. If there are fewer than 8 the last one is
       repeated: how many there are is known from the term. From 8 on zeros. */
    if (unlikely(m >> 8)) {
        u32 buf[80];
        __asm__("" : "+r"(m)); /* a branch, so that nothing of this is done for the others */
        if (unlikely(m & OVER)) {
            if (STREAM_ODD_LET(n, m)) {
                m &= REST;
                if (!m) { v = _mm_setzero_si128(); goto few; }
            } else {
                far_key(buf, fr, m, *term);
                goto words;
            }
        }
        const u32 *from = fr;
        u32 low = __builtin_ctzll(m);
        m >>= low;
        from += low;
        if (m >> 8) {
            u32 c = __builtin_popcountll(m);
            if (likely(!(m >> 16) && c <= 12)) {
                store8(buf, _mm256_permutevar8x32_epi32(load8(from), load8(order_of[(u8)m])));
                store8(buf + __builtin_popcount((u8)m), _mm256_permutevar8x32_epi32(load8(from + 8), load8(order_of[m >> 8])));
                store8(buf + (c > 8 ? c : 8), _mm256_setzero_si256());
            } else far_key(buf, from, m, *term);
            if (c <= 4) { v = _mm_loadu_si128((const __m128i *)buf); goto few; }
words:
            a = load8(buf);
            __m128i rest = _mm_loadu_si128((const __m128i *)(buf + 8));
            b = _mm256_inserti128_si256(_mm256_castsi128_si256(rest), t, 1);
            w = _mm_xor_si128(rest, t);
            goto many;
        }
        a = _mm256_permutevar8x32_epi32(load8(from), row(m));
        if (likely((int8_t)row_of[m][7] >= 0)) { v = lo128(a); goto few; }
        goto eight;
    }
    if (likely((int8_t)row_of[m][7] >= 0)) { v = lo128(_mm256_permutevar8x32_epi32(load8(fr), row(m))); goto few; }
    if (!m) { v = _mm_setzero_si128(); goto few; }
    a = _mm256_permutevar8x32_epi32(load8(fr), row(m));
eight:
    b = _mm256_inserti128_si256(_mm256_setzero_si256(), t, 1);
many:
    {
        u32 hash = line_hash(a, w);
        s->key = a;
        s->more = b;
        s->few = 0;
#ifdef HC2_THREADS
        if (both) {
            u64 i = hash & G.memo_mask;
            s->at = both == 1 ? hash : i;
            const Memo GS *r = RECORD_OF(Memo, MEMO_AT, i);
            if (!_mm256_testz_si256(_mm256_xor_si256(b, *((const __m256i_u GS *)r + 1)), BUT_LAST_2)) return 0;
            a = _mm256_xor_si256(a, *(const __m256i_u GS *)r);
            if (unlikely(!_mm256_testz_si256(a, a))) return 0;
            FOUND(r);
        }
        s->at = hash & G.own_mask;
#else
        s->at = hash & G.memo_mask;
#endif
        Memo OWN_GS *at = AT(s->at);
        if (!_mm256_testz_si256(_mm256_xor_si256(b, *((const __m256i_u OWN_GS *)at + 1)), BUT_LAST_2)) return 0;
        a = _mm256_xor_si256(a, *(const __m256i_u OWN_GS *)at);
        if (unlikely(!_mm256_testz_si256(a, a))) return 0;
        if (both != 2) s->val = OWN_VAL(*(const volatile u32 OWN_GS *)&at->val);
        if (both) s->ty = *(const volatile u32 OWN_GS *)&at->ty;
        return 1;
    }
few:;
    {
        u32 hash = short_hash(v, t);
        a = _mm256_inserti128_si256(_mm256_castsi128_si256(v), t, 1);
        s->key = a;
        s->few = 1;
#ifdef HC2_THREADS
        if (both) {
            u64 i = hash & G.memo4_mask;
            s->at = both == 1 ? hash : i;
            const Memo4 GS *r = RECORD_OF(Memo4, MEMO4_AT, i);
            if (!_mm256_testz_si256(_mm256_xor_si256(a, *(const __m256i_u GS *)r), BUT_LAST_2)) return 0;
            FOUND(r);
        }
        s->at = hash & G.own4_mask;
#else
        s->at = hash & G.memo4_mask;
#endif
        Memo4 OWN_GS *at = AT4(s->at);
        if (!_mm256_testz_si256(_mm256_xor_si256(a, *(const __m256i_u OWN_GS *)at), BUT_LAST_2)) return 0;
        if (both != 2) s->val = OWN_VAL(*(const volatile u32 OWN_GS *)&at->val);
        if (both) s->ty = *(const volatile u32 OWN_GS *)&at->ty;
        return 1;
    }
#endif
#if WIDE
    return 0;
#endif
}
/* With 0 for each of the two that is not there. */
INLINE void look(Slot *s, const Expr *n, const u32 *term, const u32 *fr, u32 lv, u32 *val, u32 *ty) {
    int r = find(s, n, term, fr, lv, 1);
    *val = r ? s->val : 0;
    *ty = r ? s->ty : 0;
}
/* Writes the whole line, as what is there may have been replaced in the meantime. With AVX2 a 0 stands for what is in the
   key, see take_type and look_ty. */
#if WIDE
INLINE void put_line(const Slot *s, u64 i, u32 val, u32 ty) {
    __asm__("" : "+r"(i)); /* or Clang has each `find` compute the address for this too */
    LINES_OF;
    *KEY_OF(i) = s->key;
    if (__builtin_constant_p(ty) && !ty) FACTS_OF(i)->both = val;
    else { FACTS_OF(i)->val = val; FACTS_OF(i)->ty = ty; }
}
#else
/* One test of `few` for all of it: with a second one for what is given the callers get hundreds of instructions more. */
#define PUT_LINE(s, i, i4, ...) do { \
    if ((s)->few) { Memo4 OWN_GS *at = AT4(i4); *(__m256i_u OWN_GS *)at = (s)->key; __VA_ARGS__; } \
    else { Memo OWN_GS *at = AT(i); *(__m256i_u OWN_GS *)at = (s)->key; *((__m256i_u OWN_GS *)at + 1) = (s)->more; __VA_ARGS__; } \
} while (0)
#endif
/* The value after a find for it alone that had none. */
INLINE void keep_val(const Slot *s, u32 val) {
#if WIDE
    put_line(s, s->at, val, 0);
#else
    PUT_LINE(s, s->at, s->at, at->val = val);
#endif
}
#ifndef HC2_THREADS
INLINE void keep(const Slot *s, u32 val, u32 ty) {
#if WIDE
    put_line(s, s->at, val, ty);
#else
    PUT_LINE(s, s->at, s->at, at->val = val; at->ty = ty);
#endif
}
#define keep_with(s, val, ty) keep(s, val, ty)
#define own_value(s) 0u /* the find has said it */
#else
/* The number of a new record of T, which `...` fills, goes to a place. If there is no room the next one looks again, and before
   the next check all is forgotten. */
#define PUT_RECORD(T, table, i, ...) do { \
    u64 id_ = G.record_top, end_ = id_ + sizeof(T) / 8; \
    if (likely(end_ <= G.record_end)) G.record_top = end_; \
    else if (!(id_ = records_more(sizeof(T) / 8))) break; \
    T GS *at = (T GS *)RECORD(T, id_); \
    __VA_ARGS__; \
    __atomic_store_n(PLACE_AT(table, i), (u32)id_, __ATOMIC_RELEASE); \
} while (0)
/* A type, which is no 0, and the value or 0. */
INLINE void put_record(const Slot *s, u64 i, u64 i4, u32 val, u32 ty) {
#if WIDE
    (void)i4;
    PUT_RECORD(Record, MEMO_AT, i, *(__m512i_u GS *)at->key = s->key; at->facts.val = val; at->facts.ty = SURE(ty));
#else
    if (s->few) PUT_RECORD(Memo4, MEMO4_AT, i4, *(__m256i_u GS *)at = s->key; at->val = val; at->ty = SURE(ty));
    else PUT_RECORD(Memo, MEMO_AT, i, *(__m256i_u GS *)at = s->key; *((__m256i_u GS *)at + 1) = s->more; at->val = val; at->ty = SURE(ty));
#endif
}
/* After a find for both: the type and what was found of the value, which may be 0. */
INLINE void keep_with(const Slot *s, u32 val, u32 ty) { put_record(s, s->at & G.memo_mask, s->at & G.memo4_mask, val, ty); }
/* The value as well, which then is also in the own line, where a find for it alone looks. */
INLINE void keep(const Slot *s, u32 val, u32 ty) {
#if WIDE
    put_line(s, s->at & G.own_mask, SURE(val), 0);
#else
    PUT_LINE(s, s->at & G.own_mask, s->at & G.own4_mask, at->val = SURE(val));
#endif
    keep_with(s, val, ty);
}
/* After a find for both that gave no value: the one that the own line has, or 0. */
INLINE u32 own_value(const Slot *s) {
#if WIDE
    u64 i = s->at & G.own_mask;
    LINES_OF;
    return !_mm512_cmpneq_epi32_mask(*KEY_OF(i), s->key) ? FACTS_OF(i)->val : 0;
#else
    if (s->few) {
        const Memo4 *at = AT4(s->at & G.own4_mask);
        return _mm256_testz_si256(_mm256_xor_si256(s->key, *(const __m256i_u *)at), BUT_LAST_2) ? at->val : 0;
    }
    const Memo *at = AT(s->at & G.own_mask);
    if (!_mm256_testz_si256(_mm256_xor_si256(s->more, *((const __m256i_u *)at + 1)), BUT_LAST_2)) return 0;
    __m256i a = _mm256_xor_si256(s->key, *(const __m256i_u *)at);
    return _mm256_testz_si256(a, a) ? at->val : 0;
#endif
}
#endif
/* The type if it is there, or 0. Then `val` has the value if that is there, for keep_ty. */
INLINE u32 look_ty(Slot *s, const Expr *n, const u32 *term, const u32 *fr, u32 lv, u32 *val) {
    int r = find(s, n, term, fr, lv, 2);
    *val = 0;
#ifdef HC2_THREADS /* a record has the type */
    return r ? s->ty : 0;
#else
    if (!r) return 0;
    if (likely(s->ty)) return s->ty;
#if WIDE
    *val = FACTS_OF(s->at)->val;
#else
    if (s->few) s->key = _mm256_blend_epi32(s->key, *(const __m256i_u GS *)AT4(s->at), 0x40);
    else s->more = _mm256_blend_epi32(s->more, *((const __m256i_u GS *)AT(s->at) + 1), 0x40);
#endif
    return 0;
#endif
}
/* The type after a look_ty that had none. */
INLINE void keep_ty(const Slot *s, u32 val, u32 ty) {
#ifdef HC2_THREADS
    put_record(s, s->at, s->at, val, ty);
#elif WIDE
    put_line(s, s->at, val, ty);
#else
    (void)val; /* it is in the key */
    PUT_LINE(s, s->at, s->at, at->ty = ty);
#endif
}

/* ---- Evaluation */
static PN u32 (ev_miss)(u32 e, const u32 *fr, u32 lv);
static PN u32 (ev_app)(u32 e, const u32 *fr, u32 lv);
INLINE u32 (ev_app_at)(u32 id, u32 e, const u32 *fr, u32 lv);
static PN u32 (apply)(u32 f, const u32 *x, u32 n);
INLINE int names_up(const Expr *n, u32 args);
INLINE int gives_argument(const Expr *n);
static PN u32 field_apart(u32 s, u32 ind, u32 idx);
static PN u32 (type_new)(u32 v);
static PN u32 (whnf_new)(u32 v);
static PN u32 (infer_new)(u32 e, const u32 *fr, u32 lv);
static PN u32 (unfold)(u32 v);
static PN u32 (core_new)(u32 v);
static PN u32 (field)(u32 s, u32 ind, u32 idx, u32 rest, u32 *need);
static PN int compare(u32 a, u32 b, int types);

/* Without unfolding a definition at the head. That of a constant is not kept: its `core` is a list. */
INLINE u32 (whnf_core)(u32 v) {
    Val GS *n = V(v);
    if (unlikely(n->tag == V_CONST)) return core_new(v);
    if (n->core) return n->core;
    /* Most that are asked for the first time have a constant that no rule is for. Only constants have that flag. */
    if (n->tag == V_APP && likely(V(n->a)->flags & F_INERT)) return n->core = v;
    return core_new(v);
}
/* That of the head too. Half of all calls ask for what is known. */
INLINE u32 (whnf)(u32 v) {
    const Val GS *n = V(v);
    if (n->tag != V_APP && n->tag != V_PROJ && n->tag != V_CONST) return v;
    return n->wh ? n->wh : whnf_new(v);
}
/* The same for the checks of terms, which seldom need it: then it takes none of their registers. */
static PN __attribute__((noinline)) u32 whnf_apart(u32 v) { return whnf(v); }
INLINE u32 (type_of)(u32 v) { u32 t = V(v)->ty; return likely(t) ? t : type_new(v); }

/* A literal, a constant with a universe that has to be made, and all that is refused. */
static PN __attribute__((noinline)) u32 (atom_odd)(u32 e, u32 lv) {
    const Expr *n = E(e);
    int own = n->flags & HAS_PARAM; /* it depends on lv */
    u32 v = 0;
    if (likely(n->tag == E_CONST)) {
        u32 d = n->a < G.env.nnames ? G.env.by_name[n->a] : NONE, c = n->c;
        if (unlikely(d >= G.visible)) return stop(S_VISIBLE);
        /* Whoever reads the constant relies on this. */
        if (unlikely(G.env.decls[d].nparams_u != c)) return stop(S_LEVEL);
        if (unlikely(c > MOST_ARGS / 2)) return stop(S_WIDE);
        u32 buf[MOST_ARGS];
        store8(buf, _mm256_setzero_si256());
        if (unlikely(c > 8)) memset(buf + c, 0, 32);
        const u32 *us = G.env.us + n->b;
        for (u32 i = 0; i < c; i++) if (unlikely(!(buf[i] = level(us[i], lv)))) return 0;
        v = intern(head_words(V_CONST, c, d, 0, 0), buf, c);
    } else if (n->tag == E_NAT) {
        if (G.env.nat >= G.visible) return stop(S_VISIBLE);
        v = mk(V_NAT, n->a, n->b, 0);
    } else if (n->tag == E_BIG) {
        if (G.env.nat >= G.visible) return stop(S_VISIBLE);
        v = big_literal(n->a);
    } else if (n->tag == E_STR) {
        if (G.env.string >= G.visible) return stop(S_VISIBLE);
        v = mk(V_STR, n->a, 0, 0);
    } else return stop(S_KIND);
    if (v && !own) save_side(e, v);
    return v;
}
static PN u32 (atom_new)(u32 e, u32 lv);
/* Constant d for the expression e with c universes, 1 to 8, of which `x` has those that are known: all others are not above 0. */
static PN __attribute__((noinline)) u32 (atom_rest)(u32 e, u32 lv, u32 d, __m256i x) {
    const Expr *n = E(e);
    u32 buf[16], c = n->c;
    store8(buf, x);
    u32 left = _bzhi_u32(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(x, _mm256_setzero_si256()))), c);
    for (; left; left &= left - 1) {
        u32 i = __builtin_ctz(left);
        if (unlikely(!(buf[i] = level(G.env.us[n->b + i], lv)))) return 0;
    }
    u32 v = intern_few(head_words(V_CONST, c, d, 0, 0), load8(buf), c, 0, 0, 0);
    if (v && !(n->flags & HAS_PARAM)) save_side(e, v);
    return v;
}
/* The same with nothing known. That the numbers of its levels are in `lv_closed` was seen in the beginning. */
INLINE u32 atom_const(u32 e, const Expr *n, u32 lv, u32 d, u32 c) {
    __m256i x = _mm256_setzero_si256();
    const int *us = (const int *)G.env.us + n->b, *closed = (const int *)G.lv_closed;
#if WIDE
    __mmask8 some = _bzhi_u32(0xff, c);
    x = _mm256_mmask_i32gather_epi32(x, some, _mm256_maskz_loadu_epi32(some, us), closed, 4);
#else
    __m256i some = load8(low_words[c]);
    x = _mm256_mask_i32gather_epi32(x, closed, _mm256_maskload_epi32(us, some), some, 4);
#endif
    if (likely(lv)) {
        /* Now a name is what it is in the list, and a level is not like any. */
        __m256i names = _mm256_xor_si256(x, _mm256_set1_epi32((int)BARE_PARAM));
        __asm__("" : "+x"(names)); /* or Clang does this for each name again */
        const Val GS *l = V(lv);
        /* From the last one, so that the first of equal ones counts. */
        u64 half = l->n / 2;
        const u32 GS *to = l->x;
        const u32 GS *at = to + half;
        do {
            at--;
#if WIDE
            __mmask8 is = _mm256_cmpeq_epi32_mask(names, _mm256_set1_epi32(at[0]));
            x = _mm256_mask_set1_epi32(x, is, at[half]);
#else
            x = _mm256_blendv_epi8(x, _mm256_set1_epi32(at[half]), _mm256_cmpeq_epi32(names, _mm256_set1_epi32(at[0])));
#endif
        } while (at != to);
    }
    /* All c are levels: none is 0, nor a name that the list does not have. */
#if WIDE
    if (unlikely(_mm256_cmpgt_epi32_mask(x, _mm256_setzero_si256()) != some)) return atom_rest(e, lv, d, x);
#else
    if (unlikely(!_mm256_testc_si256(_mm256_cmpgt_epi32(x, _mm256_setzero_si256()), some))) return atom_rest(e, lv, d, x);
#endif
    return intern_few(head_words(V_CONST, c, d, 0, 0), x, c, 1, 0, 0);
}
/* One that has no value in SIDE_OF, nor the declaration there as `atom_new` has it. */
static PN __attribute__((noinline)) u32 (atom_first)(u32 e, u32 lv) {
    const Expr *n = E(e);
    int own = n->flags & HAS_PARAM; /* it depends on lv */
    if (n->tag == E_SORT) {
        u32 l = level(n->a, lv), v = l ? mk(V_SORT, l, 0, 0) : 0;
        if (v && !own) save_side(e, v);
        return v;
    }
    if (unlikely(n->tag != E_CONST || n->a >= G.env.nnames)) return atom_odd(e, lv);
    u32 d = G.env.by_name[n->a], c = n->c;
    if (unlikely(d >= G.visible || G.env.decls[d].nparams_u != c || c > 8)) return atom_odd(e, lv);
    if (own && likely(c)) { save_side(e, d + 1); return atom_new(e, lv); }
    u32 v = c ? atom_const(e, n, lv, d, c) : mk(V_CONST, d, 0, 0);
    if (unlikely(!v)) return atom_odd(e, lv);
    save_side(e, v);
    return v;
}
/* A constant, universe or literal. In SIDE_OF is one more than the declaration for a constant with 1 to 8 universes that depend
   on lv, once the declaration was seen to have as many. Whether that is visible is asked each time. */
INLINE u32 atom_made(u32 e, u32 lv) {
    const Expr *n = E(e);
    COUNT(11, 1);
    u32 d = SIDE_OF(e) - 1;
    if (unlikely(d >= G.visible)) return atom_first(e, lv);
    u32 v = atom_const(e, n, lv, d, n->c);
    if (unlikely(!v)) return atom_odd(e, lv);
    return v;
}
static PN __attribute__((noinline)) u32 (atom_new)(u32 e, u32 lv) { return atom_made(e, lv); }
/* A term as the table of atoms has it: spread, and another number for each term, as the factor is odd. The records of applications
   have it for their heads, so that nothing is multiplied for these. */
#define ATOM_KEY(e) ((e) * 0x9e3779b1u)
#define ATOM_TERM(key) ((key) * 0x0e8b2f51u)
_Static_assert(ATOM_TERM(ATOM_KEY(1u)) == 1, "the inverse");
/* Where one that depends on lv may be. The instruction gives something of the exclusive or of both alone, so one of them is
   spread. The bits that are taken need no shift. */
#define ATOM_PLACE(key, lv) (_mm_crc32_u32(key, lv) & G.atom_mask)
#ifdef HC2_THREADS /* one table for all, whose places name records like those of lines */
#define ATOM_ID(i) __atomic_load_n(PLACE_AT(ATOMS_AT, i), __ATOMIC_ACQUIRE)
#define ATOM_AT(id) RECORD(Atom, id)
#else
#define ATOM_ID(i) (i)
#define ATOM_AT(id) ((Atom GS *)OFF(ATOMS_AT + (u64)(id)))
#endif
/* The record at the place for this key, if it is that of the key.
   Clang would compute the address of the record in an instruction of its own. */
#define AGAIN_ID(id) ({ u64 id_ = (id); __asm__("" : "+r"(id_)); id_; })
INLINE int atom_there(u64 id, u32 key, u32 lv) {
    return likely(ATOM_AT(id)->key == key) && likely(ATOM_AT(AGAIN_ID(id))->lv == lv); /* no empty place has a key, see hc2_clear and shared_clear */
}
static PN __attribute__((noinline)) u32 (atom_miss)(u32 key, u32 lv) {
    u32 v = atom_made(ATOM_TERM(key), lv);
    if (likely(v)) {
        u32 i = ATOM_PLACE(key, lv);
#ifdef HC2_THREADS
        PUT_RECORD(Atom, ATOMS_AT, i, at->key = key; at->lv = lv; at->val = v);
#else
        Atom GS *at = ATOM_AT(i);
        at->key = key; at->lv = lv; at->val = v;
#endif
    }
    return v;
}
INLINE u32 (atom_of)(u32 key, u32 lv) {
    u64 id = ATOM_ID(ATOM_PLACE(key, lv));
    return likely(atom_there(id, key, lv)) ? ATOM_AT(AGAIN_ID(id))->val : atom_miss(key, lv);
}
INLINE u32 (atom_in)(u32 e, u32 lv) { return atom_of(ATOM_KEY(e), lv); }
INLINE u32 (atom)(u32 e, u32 lv) {
    if (E(e)->flags & HAS_PARAM) return atom_in(e, lv);
    u32 v = SIDE_OF(e);
    return likely(v) ? v : atom_new(e, 0);
}

#define BARE (1u << E_FVAR | 1u << E_SORT | 1u << E_CONST | 1u << E_NAT | 1u << E_BIG | 1u << E_STR)
/* The value of a variable. That a term reads none from 62 up is known before any part of it is looked at. */
INLINE u32 var(const Expr *n, const u32 *fr) {
#ifdef HC2_ASSERT
    if (!fr[n->a]) __builtin_trap();
#endif
    return fr[n->a];
}
/* One that somebody reads has a value: if not, something else here is wrong, and nothing goes on with that. */
INLINE u32 read_var(const u32 *fr, u32 i) { u32 v = fr[i]; return likely(v) ? v : stop(S_SHAPE); }
/* What the table says is the value of e. */
INLINE u32 checked(u32 val, u32 e, const u32 *fr, u32 lv, int app) {
#ifdef HC2_VERIFY
    static _Thread_local u32 turn;
    if (!(verifying & 1) && ++turn % HC2_VERIFY == 0) {
        verifying |= 1;
        u32 again = app ? ev_app(e, fr, lv) : ev_miss(e, fr, lv);
        verifying &= ~1u;
        if (again != val) abort();
    }
#else
    (void)e; (void)fr; (void)lv; (void)app;
#endif
    return val;
}
#ifndef HC2_THREADS
/* After a find for the value alone that has the key and no value: the type that is there stays with it. */
#if WIDE
NOINLINE u32 (ev_first)(u32 e, const u32 *fr, u32 lv, __m512i key, u64 at);
NOINLINE u32 (ev_typed)(u32 e, const u32 *fr, u32 lv, __m512i key, u64 at) {
    u32 ty = FACTS_OF(at)->ty, v = ev_first(e, fr, lv, key, at);
    if (likely(v)) FACTS_OF(at)->ty = ty; /* the last thing that was done there is to write the line, for this key and without a type */
    return v;
}
NOINLINE u32 (ev_app_typed)(u32 e, const u32 *fr, u32 lv, __m512i key, u64 at) {
    u32 ty = FACTS_OF(at)->ty, v = ev_app(e, fr, lv);
    Slot s = {.key = key, .at = at};
    if (likely(v)) keep(&s, v, ty);
    return v;
}
#else
INLINE void take_type(Slot *s) {
    if (s->few) s->key = _mm256_blend_epi32(s->key, *(const __m256i_u GS *)AT4(s->at), 0x80);
    else s->more = _mm256_blend_epi32(s->more, *((const __m256i_u GS *)AT(s->at) + 1), 0x80);
}
#endif
#endif
/* n is the expression e; whoever calls knows its tag, so that the tests of it go away. `id` is what SIDE_OF has for an application. */
INLINE u32 (ev_kept)(const Expr *n, u32 e, const u32 *term, const u32 *fr, u32 lv, int app, u32 id) {
    Slot s;
    int was = find(&s, n, term, fr, lv, 0);
    if (likely(was && s.val)) {
        return checked(s.val, e, fr, lv, app);
    }
#if !defined(HC2_THREADS) && WIDE
    if (was) return app ? ev_app_typed(e, fr, lv, s.key, s.at) : ev_typed(e, fr, lv, s.key, s.at);
#elif !defined(HC2_THREADS)
    if (was) take_type(&s);
#endif
    u32 v = app ? ev_app_at(id, e, fr, lv) : ev_miss(e, fr, lv);
    if (likely(v)) keep_val(&s, v);
    return v;
}
/* A lambda, function type, projection or let. */
INLINE u32 miss_of(u32 e, const u32 *fr, u32 lv);
/* A let has no copies, so its own number is in the key. */
NOINLINE u32 (ev_let)(u32 e, const u32 *fr, u32 lv) { return ev_kept(E(e), e, &e, fr, lv, 0, 0); }
/* One of the others that has no value yet. The place for it comes in registers. */
#if WIDE
#define SLOT_ARGS __m512i key, u64 at
#define SLOT_OF(s) (s).key, (s).at
#else
#define SLOT_ARGS __m256i key, __m256i more, u64 at, __typeof__(((Slot *)0)->few) few
#define SLOT_OF(s) (s).key, (s).more, (s).at, (s).few
#endif
NOINLINE u32 (ev_first)(u32 e, const u32 *fr, u32 lv, SLOT_ARGS) {
    Slot s;
    s.key = key; s.at = at;
#if !WIDE
    s.more = more; s.few = few;
#endif
    u32 v = SURE(miss_of(e, fr, lv));
    if (likely(v)) keep_val(&s, v);
    return v;
}
INLINE u32 ev_found(u32 e, const u32 *fr, u32 lv) {
    Slot s = {0}; /* with AVX2 `find` sets only what it needs of it, and all of it is an argument below */
    int was = find(&s, E(e), &E(e)->d, fr, lv, 0);
    if (likely(was && s.val)) return checked(s.val, e, fr, lv, 0);
#if !defined(HC2_THREADS) && WIDE
    if (was) return ev_typed(e, fr, lv, s.key, s.at);
#elif !defined(HC2_THREADS)
    if (was) take_type(&s);
#endif
    return ev_first(e, fr, lv, SLOT_OF(s));
}
#if WIDE
/* Apart, so that the usual way needs no stack. */
NOINLINE u32 (ev_other_far)(u32 e, const u32 *fr, u32 lv) { return ev_found(e, fr, lv); }
#endif
NOINLINE u32 (ev_other)(u32 e, const u32 *fr, u32 lv) {
#if WIDE
    if (unlikely(E(e)->info >= 4096)) return (ev_other_far)(e, fr, lv);
#endif
    return ev_found(e, fr, lv);
}
/* Only with AVX-512, as with AVX2 it takes more instructions to make such a value. One of these is added to the number of a
   record in SIDE_OF, which is a multiple of 32, so that nobody has to look into the record for what it is. FLAT: every argument
   has its value with the record or is a variable near, there are at most 8 of them, and the head is a value (V), or an atom that
   depends on the universes (A). SOME: the same, but some arguments are to be evaluated. OF_VAR: the head is a variable, with
   any arguments. The few others have none of these, see ev_head. */
#define FLAT_V 1u
#define FLAT_A 2u
#define OF_VAR 4u
#define SOME_V 8u
#define SOME_A 16u
#if WIDE
INLINE u32 ev_ready(u32 id, const u32 *fr, u32 lv);
#endif
INLINE u32 (ev)(u32 e, const u32 *fr, u32 lv) {
    if (E(e)->tag == E_APP) {
        u32 id = SIDE_OF(e);
#if WIDE
        /* To look for these in the memo table costs as much as to make them, and more if they are not there. */
        if (id & (FLAT_V | FLAT_A)) return ev_ready(id, fr, lv);
#endif
        return ev_kept(E(e), e, &E(e)->d, fr, lv, 1, id);
    }
    __asm__("" : "+r"(e)); /* or the tag is in a register for that too */
    const Expr *n = E(e);
    u32 tag = n->tag;
    if (tag == E_BVAR) return read_var(fr, n->a);
    if ((BARE | 1u << E_LET) >> tag & 1) return tag == E_LET ? ev_let(e, fr, lv) : atom(e, lv);
    return ev_other(e, fr, lv);
}
/* The same for the places where the memo table has the value in less than a third of the cases: to look there, and to write
   it there afterwards, costs more than it saves. The terms within this one are looked up. */
INLINE u32 (ev_top)(u32 e, const u32 *fr, u32 lv) {
    if (E(e)->tag != E_APP) return ev(e, fr, lv);
#if WIDE
    u32 id = SIDE_OF(e);
    if (id & (FLAT_V | FLAT_A)) return ev_ready(id, fr, lv);
#endif
    return ev_app(e, fr, lv);
}
#define ev_top(...) SURE((ev_top)(__VA_ARGS__))

COLD u64 make_mask(u32 d);
/* Which of the first arguments of declaration d, which may be seen, are proofs: 56 bits, and other things above them. */
INLINE u64 mask_of(u32 d) { u64 m = __atomic_load_n(&G.pmask[2 * (u64)d], __ATOMIC_ACQUIRE); return likely(m) ? m : make_mask(d); }
#define PROOFS(mask) ((mask) & ((1ull << 56) - 1))
/* The same for the arguments that the value f still takes. */
INLINE u64 proofs_of(u32 f) {
    const Val GS *h = V(f);
    u32 k = 0;
    if (h->tag == V_APP) { k = h->n; h = V(h->a); }
    return h->tag == V_CONST && k < 56 ? PROOFS(mask_of(h->a)) >> k : 0;
}
/* What the evaluation of an application needs to know of it. */
COLD u32 (long_spine)(u32 e) {
    u64 id = G.spine_top;
    if (unlikely(!RECORD_ROOM(id, 32))) return stop(S_ROOM);
    SP(id)->kind = H_LONG;
    SP(id)->terms = 0;
    G.spine_top += 32;
    __asm__("" ::: "memory");
    return save_side(e, id);
}
/* How a record begins, for each number of arguments that is missing to MOST_KEPT. The head, `terms` and the kind come later. */
#define START(n) { (n) << 16 | V_APP, 0, VAL_BYTES(n), 0, n, 0, ((n) < 8 ? (n) : 8) * sizeof *low_words START_POS(n) }
#define FROM 0x0706050403020100ull
#if WIDE
#define START_POS(n) , { FROM, n > 8 ? FROM + 0x0808080808080808 : SAME_BYTES(n > 8 ? 8 : n) }
#else
#define START_POS(n)
#endif
static const struct { u32 first, head; u16 bytes, terms; u8 n, kind; u16 low;
#if WIDE
    u64 pos[2];
#endif
} spine_start[MOST_KEPT] __attribute__((aligned(16))) = {
    START(16), START(15), START(14), START(13), START(12), START(11), START(10), START(9),
    START(8), START(7), START(6), START(5), START(4), START(3), START(2), START(1) };
_Static_assert(sizeof *spine_start == (WIDE ? 32 : 16), "see make_spine");
NOINLINE u32 (make_spine)(u32 e) {
    /* The arguments come from the last to the first, so what is known of them goes from the ends down. */
    u32 x[MOST_KEPT + 16], terms = 0, closed = 0;
    COUNT(12, 1);
    u64 self = e, h; /* 64 bits, or each use of them has an instruction more */
    int64_t i = MOST_KEPT;
    store8(x + MOST_KEPT, _mm256_setzero_si256());
    uint8_t pos[MOST_KEPT + 16] = {0};
    const Expr *hn = E(e);
    __asm__("" : "+r"(self));
    h = self;
    do {
        int below;
        __asm__("sub $1, %0" : "+r"(i), "=@ccc"(below)); /* or Clang counts in several registers */
        if (unlikely(below)) return long_spine(self);
        const u64 at_h = h;
        u32 y = E(at_h)->b;
#if defined(HC2_EXPRS) && !defined(HC2_ASSERT) /* Clang would copy h first */
        __asm__("mov %c1(,%0,8), %k0" : "+r"(h) : "i"(HC2_EXPRS + offsetof(Expr, a)));
#else
        h = E(at_h)->a;
#endif
        const Expr *a = E(y);
        u32 tag = a->tag;
        u32 near;
        if (tag == E_BVAR && ({ near = a->a; int is; __asm__("sub %2, %0" : "+r"(near), "=@ccc"(is) : "i"(NEAR)); is; })) pos[i] = near;
        else if (likely(a->info)) terms |= 1u << i;
        else if (!(a->flags & HAS_PARAM)) closed |= 1u << i; /* it is always the same value */
        else terms |= 1u << i;
        x[i] = y;
    } while (E(h)->tag == E_APP);
    __asm__("" : "+r"(h));
    hn = E(h);
    u32 kind, d = hn->tag == E_CONST && hn->a < G.env.nnames ? G.env.by_name[hn->a] : NONE;
    if (d < G.visible) {
        u32 erased = PROOFS(mask_of(d)) << i & ((1u << MOST_KEPT) - 1);
        terms &= ~erased;
        closed &= ~erased;
        for (; erased; erased &= erased - 1) { u32 k = __builtin_ctz(erased); x[k] = ERASED; pos[k] = 0; }
    }
    for (; closed; closed &= closed - 1) { /* this may write records */
        u32 k = __builtin_ctz(closed), y = x[k];
        const Expr *at = E(y);
        if (BARE >> at->tag & 1) x[k] = atom(y, 0);
        else {
            ENTER_PART();
            x[k] = at->tag == E_APP ? ev_kept(at, y, &at->d, G.fsp, 0, 1, SIDE_OF(y)) : ev(y, G.fsp, 0);
        }
    }
#define FLAT_OR(k) (H_FLAT_##k + (terms != 0)) /* and see below */
    _Static_assert(H_VALUE == H_FLAT_VALUE + 1 && H_ATOM == H_FLAT_ATOM + 1 && H_VAR == H_FLAT_VAR + 1, "the lowest bit");
    if (hn->tag == E_CONST) {
        if (unlikely(names_up(hn, MOST_KEPT - i))) kind = H_UP;
        else if (unlikely(gives_argument(hn))) kind = H_TERM;
        else if (!(hn->flags & HAS_PARAM)) {
            if (!(h = atom(h, 0))) return 0;
            kind = V(h)->a == G.env.succ ? H_SUCC : FLAT_OR(VALUE);
        } else kind = WIDE ? H_ATOM : FLAT_OR(ATOM);
    } else if (hn->tag == E_BVAR) { kind = WIDE ? H_VAR : FLAT_OR(VAR); h = hn->a; }
    else kind = H_TERM;
    u64 id = G.spine_top;
    if (unlikely(!RECORD_ROOM(id, 96))) return stop(S_ROOM);
    Spine GS *s = SP(id);
    /* The room is for 8 or 16 words, so what is after the arguments is a part of the record. */
    __m128i at = _mm_loadu_si128((const __m128i *)(pos + i));
    u64 twice = i * (sizeof *spine_start / 8); /* or it is no address */
    __asm__("" : "+r"(twice));
#if WIDE
    /* From where there are no arguments in `pos` it is zero. */
    at = _mm_max_epu8(at, *(const __m128i *)((const char *)spine_start + 8 * twice + 16));
#endif
    *(__m128i_u GS *)s = *(const __m128i *)((const char *)spine_start + 8 * twice);
    *(__m128i_u GS *)s->pos = at;
    *(__m256i_u GS *)s->x = load8(x + i);
    if (i < MOST_KEPT - 8) {
        *(__m256i_u GS *)(s->x + 8) = load8(x + i + 8);
        kind |= H_MANY; /* and it is not flat */
        G.spine_top += 32;
    }
    s->head = kind == H_ATOM || kind == H_FLAT_ATOM ? ATOM_KEY((u32)h) : h;
    s->kind = kind;
    s->terms = terms >> i;
    G.spine_top += 64;
    __asm__("" ::: "memory");
    if (WIDE) id |= kind == H_FLAT_VALUE ? FLAT_V : kind == H_VALUE ? SOME_V : (kind & 15) == H_VAR ? OF_VAR : kind != H_ATOM ? 0 : terms ? SOME_A : FLAT_A;
    return save_side(self, id);
}

#if !WIDE
/* x with values of the frame where a byte of `pos` has its top bit. The rest of that byte is which one, 0 to 15. */
INLINE __m256i place_words(__m256i x, u64 pos, const u32 *fr) {
    __m256i at = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(pos));
    __asm__("" : "+x"(at)); /* or Clang makes four instructions of the shift */
    __m256 near = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(load8(fr), at));
    __m256 far = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(load8(fr + 8), at));
    __m256 got = _mm256_blendv_ps(near, far, _mm256_castsi256_ps(_mm256_slli_epi32(at, 28)));
    return _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(x), got, _mm256_castsi256_ps(at)));
}
#endif
/* The arguments of a record in a frame, then zeros: 8 words, or 16 if there are more. */
INLINE void spine_words(u32 *out, const Spine GS *s, const u32 *fr, int few) {
#if WIDE
    (void)few; /* one load has all 16 */
    __m512i at = _mm512_cvtepu8_epi32(*(const __m128i_u GS *)s->pos);
    _mm512_storeu_si512(out, _mm512_permutex2var_epi32(*(const __m512i_u GS *)s->x, at, _mm512_loadu_si512(fr)));
#else
    __m256i x = gload8(s->x);
    store8(out, place_words(x, *(const u64_u GS *)s->pos, fr));
    if (unlikely(!few && s->n > 8)) {
        x = gload8(s->x + 8);
        store8(out + 8, place_words(x, *(const u64_u GS *)(s->pos + 8), fr));
    }
#endif
#ifdef HC2_ASSERT
    for (u32 i = 0; i < s->n; i++) if (!out[i] && !(s->terms >> i & 1)) __builtin_trap(); /* a term there is still to be evaluated */
    for (u32 i = s->n, end = i > 8 ? 16 : 8; i < end; i++) if (out[i] || s->x[i]) __builtin_trap();
    if (few && s->n > 8) __builtin_trap();
#endif
}

/* The arguments of the application e, which end where `end` does, and how many there are; h is the head. 0 if too many. */
INLINE u32 *spread_app(u32 *end, u32 most, u32 e, u32 *h, u32 *count) {
    u32 *p = end;
    const Expr *a = E(e);
    do {
        if (unlikely(p == end - most)) return 0;
        *--p = a->b;
        e = a->a;
        a = E(e);
    } while (a->tag == E_APP);
    *h = e;
    *count = end - p;
    return p;
}

/* The lambda f for the terms `args`: those that it ignores are not evaluated. */
NOINLINE u32 (ev_beta)(u32 f, const u32 *args, u32 n, const u32 *fr, u32 lv) {
    ENTER();
    const Val GS *v = V(f);
    u32 *sb = G.fsp, body = v->b, lv2 = v->c, i = 0;
    if (body == G.second && likely(n == 1)) return v->x[0];
    u32 *g = open_frame(v, body, E(body)->info);
    if (!frame_room(g)) return stop(S_FRAME);
    for (;;) {
        u64 mb = E(body)->info;
        u32 x = 0;
        G.fsp = g;
        if ((mb & 1) && !(x = ev(args[i], fr, lv))) { G.fsp = sb; return 0; }
        *--g = x;
        i++;
        if (i == n || E(body)->tag != E_LAM) break;
        if (E(E(body)->c)->info & OVER) break;
        body = E(body)->c;
    }
    G.fsp = g;
    u32 r = ev_top(body, g, lv2);
    G.fsp = sb;
    if (i == n || !r) return r;
    u32 rest[BUF];
    for (u32 j = i; j < n; j++) if (!(rest[j - i] = ev(args[j], fr, lv))) return 0;
    return apply(r, rest, n - i);
}

/* The same for the lambda f and a record of at most 8 arguments that are all values already. */
NOINLINE u32 (beta_ready)(u32 f, const Spine GS *s, const u32 *fr) {
    ENTER();
    const Val GS *v = V(f);
    u32 *sb = G.fsp, body = v->b, i = 1, n = s->n;
    if (body == G.second && likely(n == 1)) return v->x[0];
    u64 mb = E(body)->info;
    u32 *g = open_frame(v, body, mb);
    if (!frame_fits(g, mb)) return stop(S_FRAME); /* with its 8 words and those that store8 writes below */
    u32 words[MOST_KEPT + 8];
    spine_words(words, s, fr, 1);
    /* The first one is next to what is there. Those that no binder takes go below the frame, where nothing is yet. */
    store8(g - 8, _mm256_permutevar8x32_epi32(load8(words), _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
    for (; i < n && E(body)->tag == E_LAM && !(E(E(body)->c)->info & OVER); i++) body = E(body)->c;
    g -= i;
    G.fsp = g;
    u32 r = ev(body, g, v->c);
    G.fsp = sb;
    return likely(i == n) || !r ? r : apply(r, words + i, n - i);
}

/* One with more arguments than there is room for on the stack: they are put where the frames are. */
static PN __attribute__((noinline, cold)) u32 (ev_long)(u32 e, const u32 *fr, u32 lv) {
    u32 n = 0, h = e;
    for (; E(h)->tag == E_APP; h = E(h)->a) n++;
    if (n > MOST_LONG) return stop(S_WIDE);
    u32 *sb = G.fsp, *x = sb - ((n + 71) & ~7u), i = n;
    if (!frame_room(x)) return stop(S_FRAME);
    for (; E(e)->tag == E_APP; e = E(e)->a) x[--i] = E(e)->b;
    store8(x + n, _mm256_setzero_si256());
    G.fsp = x;
    u32 f = ev(h, fr, lv);
    for (; i < n; i++) if (!(x[i] = ev(x[i], fr, lv))) f = 0, i = n;
    if (f) f = apply(f, x, n);
    G.fsp = sb;
    return f;
}
/* An application without a record: one that is evaluated for the first time, as many never are again, or one
   with more arguments than a record has room for. */
NOINLINE u32 (ev_once)(u32 e, const u32 *fr, u32 lv) {
    ENTER_PART();
    u32 buf[MOST_ARGS + 9], h, n, *p = spread_app(buf + MOST_ARGS + 1, MOST_ARGS, e, &h, &n);
    if (unlikely(!p)) return ev_long(e, fr, lv);
    u32 f = ev(h, fr, lv);
    u32 tag = V(f)->tag;
    if (tag == V_LAM) return ev_beta(f, p, n, fr, lv);
    store8(buf + MOST_ARGS + 1, _mm256_setzero_si256());
    u32 i = 0;
    do { u32 v = ev(p[i], fr, lv); if (unlikely(!v)) return 0; p[i] = v; } while (++i < n);
    if (unlikely(tag != V_CONST)) { if (tag == V_APP) return join(f, p, n); }
    else if (unlikely(V(f)->a == G.env.succ)) return apply(f, p, n);
    return likely(V(f)->flags & F_USUAL) ? mk_app(f, p, n) : one_way_up(f, p, n);
}

/* The first words of the value with the head f. As an instruction for the same reason as in term_and_lv. */
INLINE Head app_head(const Spine GS *s, u32 f) { return head_pair(_mm_cvtsi32_si128(s->first), f); }
#if WIDE && defined(__AVX512F__)
INLINE Head ready_head(const Spine GS *s) {
    Head r;
    /* Clang forgets gs for an operand in memory, so it is written out. */
#ifdef HC2_FLAT
    __asm__("vmovq %1, %x0" : "=v"(r) : "m"(*(const u64_u *)s));
#else
    __asm__("vmovq %%gs:%1, %x0" : "=v"(r) : "m"(*(const u64_u *)(u64)s));
#endif
    return r;
}
#else
INLINE Head ready_head(const Spine GS *s) { return HEAD(_mm_cvtsi64_si128(*(const u64_u GS *)s)); }
#endif
/* The same for a record whose head is an atom that depends on lv. Its value goes from the record there without a register. */
INLINE Head atom_head(const Spine GS *s, u32 lv) {
    u32 key = s->head;
    u64 id = ATOM_ID(ATOM_PLACE(key, lv));
    if (unlikely(!atom_there(id, key, lv))) return app_head(s, atom_miss(key, lv));
#if WIDE && defined(HC2_THREADS) && defined(__AVX512F__) && !defined(HC2_FLAT)
    Head r;
    __asm__("vpinsrd $1, %%gs:%c[at](,%[id],8), %x[first], %x[r]" : [r] "=x"(r) : [first] "x"(_mm_cvtsi32_si128(s->first)), [id] "r"(id),
            [at] "i"(NO_RECORD_AT + offsetof(Atom, val)));
    return r;
#else
    return app_head(s, ATOM_AT(id)->val);
#endif
}

#if WIDE
/* The value of a term with FLAT_V or FLAT_A. */
INLINE u32 ev_ready(u32 id, const u32 *fr, u32 lv) {
#define READY_WORDS(s) _mm512_castsi512_si256(_mm512_permutex2var_epi32(*(const __m512i_u GS *)(s)->x, \
        _mm512_cvtepu8_epi32(*(const __m128i_u GS *)(s)->pos), _mm512_loadu_si512(fr)))
    if (id & FLAT_V) {
        const Spine GS *s = (const Spine GS *)OFF((u64)id - FLAT_V);
        return intern_few(ready_head(s), READY_WORDS(s), 0, 0, s, 1);
    }
    const Spine GS *s = (const Spine GS *)OFF((u64)id - FLAT_A);
    return intern_few(atom_head(s, lv), READY_WORDS(s), 0, 0, s, 1);
}
#endif
/* The same as spine_words, with those evaluated that are terms. */
INLINE int spine_values(u32 *out, const Spine GS *s, const u32 *fr, u32 lv, int few) {
    spine_words(out, s, fr, few);
    u32 m = s->terms;
    if (WIDE && few) { /* then the number had SOME_V or SOME_A, which make_spine gives only if there are terms */
#ifdef HC2_ASSERT
        if (!m) __builtin_trap();
#endif
        if (!m) __builtin_unreachable();
    }
    for (; m; m &= m - 1) { u32 i = __builtin_ctz(m), v = ev(s->x[i], fr, lv); if (unlikely(!v)) return 0; out[i] = v; }
    return 1;
}
NOINLINE u32 (ev_up)(const u32 *fr, u32 lv, const Spine GS *s);
/* With another head than a constant or a value, or with more than 8 arguments. */
NOINLINE u32 (ev_head)(u32 e, const u32 *fr, u32 lv, const Spine GS *s);
#if WIDE
NOINLINE u32 (ev_var)(u32 id, u32 e, const u32 *fr, u32 lv);
#endif
/* The two kinds that nearly all have. The head comes last, so that no call has to keep it. */
INLINE u32 ev_common(const u32 *fr, u32 lv, const Spine GS *s, int atom) {
    u32 words[MOST_KEPT + 8];
    if (!spine_values(words, s, fr, lv, 1)) return 0;
    if (!atom) return intern_few(ready_head(s), load8(words), 0, 0, s, 1);
    return intern_few(atom_head(s, lv), load8(words), 0, 0, s, 1);
}
#if WIDE
NOINLINE u32 (ev_atom)(u32 id, const u32 *fr, u32 lv) { ENTER_PART(); return ev_common(fr, lv, (const Spine GS *)OFF((u64)id - SOME_A), 1); }
NOINLINE u32 (ev_value)(u32 id, const u32 *fr, u32 lv) { ENTER_PART(); return ev_common(fr, lv, (const Spine GS *)OFF((u64)id - SOME_V), 0); }
/* `id` is what make_spine gave. */
INLINE u32 (ev_spine)(u32 id, u32 e, const u32 *fr, u32 lv) {
    if (likely(id & SOME_A)) return ev_atom(id, fr, lv);
    if (likely(id & SOME_V)) return ev_value(id, fr, lv);
    if (likely(id & OF_VAR)) return ev_var(id, e, fr, lv);
    if (id & (FLAT_V | FLAT_A)) return ev_ready(id, fr, lv);
    return ev_head(e, fr, lv, SP(id));
}
#else
NOINLINE u32 (ev_spine)(u32 e, const u32 *fr, u32 lv, const Spine GS *s) {
    ENTER_PART();
    u32 kind = s->kind;
    if (likely(kind == H_ATOM)) return ev_common(fr, lv, s, 1);
    if (likely(kind == H_VALUE)) return ev_common(fr, lv, s, 0);
    if (kind == H_FLAT_ATOM) return ev_common(fr, lv, s, 1);
    if (kind == H_UP) return ev_up(fr, lv, s);
    return ev_head(e, fr, lv, s);
}
#endif
INLINE u32 (ev_any)(u32 e, const u32 *fr, u32 lv, const Spine GS *s, u32 kind) {
    ENTER_PART();
    u32 f = s->head, n = s->n;
    if (kind != H_VALUE && kind != H_SUCC) {
        if (likely(kind == H_VAR || (!WIDE && kind == H_FLAT_VAR))) f = read_var(fr, f);
        else {
            if (kind == H_UP) return ev_up(fr, lv, s);
            if (kind == H_LONG) return ev_once(e, fr, lv);
            f = ev(f, fr, lv);
        }
        if (f == ERASED) return f;
        if (V(f)->tag == V_LAM) {
            if (likely(!s->terms && n <= 8)) return beta_ready(f, s, fr);
            u32 args[MOST_KEPT], h;
            const u32 *x = spread_app(args + MOST_KEPT, MOST_KEPT, e, &h, &n);
            return ev_beta(f, x, n, fr, lv);
        }
    }
    u32 words[MOST_KEPT + 8];
    if (!spine_values(words, s, fr, lv, 0)) return 0;
    if (kind == H_SUCC) {
        const Val GS *a = V(words[0]);
        if (n == 1 && a->tag == V_NAT) return nat_succ(words[0]);
    } else if (V(f)->tag == V_APP) return join(f, words, n);
    else if (kind != H_VALUE && kind != H_ATOM && !(V(f)->flags & F_USUAL)) return one_way_up(f, words, n); /* make_spine did not know the head */
    return intern(app_head(s, f), words, n);
}
NOINLINE u32 (ev_head)(u32 e, const u32 *fr, u32 lv, const Spine GS *s) { return ev_any(e, fr, lv, s, s->kind & 15); } /* the last three are odd anyway */
#if WIDE
NOINLINE u32 (ev_var)(u32 id, u32 e, const u32 *fr, u32 lv) { return ev_any(e, fr, lv, (const Spine GS *)OFF((u64)id - OF_VAR), H_VAR); }
#endif

#if !WIDE
/* A record of a FLAT kind. It needs no other call as a rule, so no register is saved. */
NOINLINE u32 (ev_flat)(u32 e, const u32 *fr, u32 lv, const Spine GS *s) {
    u32 kind = s->kind, f = s->head;
    if (kind == H_FLAT_ATOM) {
        u64 id = ATOM_ID(ATOM_PLACE(f, lv));
        if (unlikely(!atom_there(id, f, lv))) return ev_spine(e, fr, lv, s);
        f = ATOM_AT(id)->val;
    } else if (kind == H_FLAT_VAR) {
        f = fr[f];
        if (unlikely(!f)) return stop_last(S_SHAPE); /* see read_var */
        if (!(V(f)->flags & F_USUAL)) return ev_head(e, fr, lv, s);
    }
    u32 words[MOST_KEPT];
    spine_words(words, s, fr, 1);
    return intern_few(app_head(s, f), load8(words), 0, 0, s, 1);
}
#endif
/* ---- An application without a record. Two of three are evaluated once and never again, and a record costs more than
   an evaluation. So SIDE_OF first says that a term was evaluated, and only the second time has a record.
   Here all arguments are looked at together: first what they are, then the values of those that are variables, and what
   SIDE_OF has for the others. That is a value if it is at least FIRST_VALUE as a signed number: records are above 2 GB, so
   they are negative, and numbers of declarations and ONCE_BEFORE are below. */
#define ONCE_BEFORE 4u /* neither FLAT_V nor FLAT_A, which `ev` asks for before it knows that there is a record */
#define FIRST_VALUE (VALS_AT >> 3)
_Static_assert(SPINES_AT >= 1ll << 31 && SPINES_AT + SPINES_MAX <= 1ll << 32 && VALS_AT + VALS_MAX <= 1ll << 34, "what SIDE_OF has tells what it is");
#define TAG_BITS 0x00ff0000 /* of the last word of an expression */
_Static_assert(offsetof(Expr, tag) == offsetof(Expr, arg) + 2 && E_BVAR == 0, "see TAG_BITS");
#define PART_OF(field) ((const int *)((const char *)EX + offsetof(Expr, field)))
/* The arguments `y` in a frame, n of them, at least one: their values go to `out`, then zeros, and the bits of those that are
   still to be evaluated are the result. */
#if WIDE
INLINE u32 args_known(u32 *out, const u32 *y, u32 n, const u32 *fr) {
    __m512i id = _mm512_loadu_si512(y), none = _mm512_setzero_si512();
    __mmask16 some = first_bits[n];
    __m512i word = _mm512_mask_i32gather_epi32(none, some, id, PART_OF(arg), 8);
    __mmask16 is_var = _mm512_mask_testn_epi32_mask(some, word, _mm512_set1_epi32(TAG_BITS)), other = _kandn_mask16(is_var, some);
    word = _mm512_mask_i32gather_epi32(word, is_var, id, PART_OF(a), 8);
    __m512i x = _mm512_mask_i32gather_epi32(none, is_var, word, fr, 4);
    /* What is no value yet is written over later. */
#ifdef HC2_FLAT
    x = _mm512_mask_i32gather_epi32(x, other, id, (const int *)OFF(SIDE_AT), 1);
#else
    __mmask16 left = other;
    __asm__("vpgatherdd %%gs:%c[at](,%[id],1), %[x]%{%[left]%}" : [x] "+&v"(x), [left] "+Yk"(left) : [id] "v"(id), [at] "i"(SIDE_AT) : "memory");
#endif
    _mm512_storeu_si512(out, x);
    /* Also a variable without a value, so that read_var sees it. */
    u32 left_over = _cvtmask16_u32(_mm512_mask_cmplt_epi32_mask(some, x, _mm512_set1_epi32(FIRST_VALUE)));
    __asm__("" : "+r"(left_over)); /* or Clang tests it in the mask register and then moves it */
    return left_over;
}
#else
INLINE u32 args_known(u32 *out, const u32 *y, u32 n, const u32 *fr) {
    __m256i id = load8(y), none = _mm256_setzero_si256(), some = load8(low_words[n]);
    __m256i word = _mm256_mask_i32gather_epi32(none, PART_OF(arg), id, some, 8);
    __m256i is_var = _mm256_and_si256(some, _mm256_cmpeq_epi32(_mm256_and_si256(word, _mm256_set1_epi32(TAG_BITS)), none));
    __m256i x = _mm256_mask_i32gather_epi32(none, PART_OF(a), id, is_var, 8);
    x = _mm256_mask_i32gather_epi32(none, (const int *)fr, x, is_var, 4);
#ifdef HC2_FLAT
    __m256i side = _mm256_mask_i32gather_epi32(none, (const int *)OFF(SIDE_AT), id, some, 1);
#else
    __m256i side = none, left = some;
    __asm__("vpgatherdd %[left], %%gs:%c[at](,%[id],1), %[side]" : [side] "+&x"(side), [left] "+&x"(left) : [id] "x"(id), [at] "i"(SIDE_AT) : "memory");
#endif
    x = _mm256_blendv_epi8(side, x, is_var);
    store8(out, x);
    /* Also a variable without a value, so that read_var sees it. */
    return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_andnot_si256(_mm256_cmpgt_epi32(x, _mm256_set1_epi32(FIRST_VALUE - 1)), some)));
}
#endif
/* The same with those evaluated that still have to be, but for `proofs`, which are ERASED. */
INLINE void args_values(u32 *out, const u32 *y, u32 n, const u32 *fr, u32 lv, u32 proofs) {
    u32 m = args_known(out, y, n, fr) & ~proofs;
    for (; proofs; proofs &= proofs - 1) out[__builtin_ctz(proofs)] = ERASED;
    for (; m; m &= m - 1) { u32 k = __builtin_ctz(m); out[k] = ev(y[k], fr, lv); }
}
/* f applied to the n terms y, where f has no F_USUAL. */
NOINLINE u32 (ev_unusual)(u32 f, const u32 *y, u32 n, const u32 *fr, u32 lv) {
    u32 x[LANES + 8];
    if (f == ERASED) return f;
    if (V(f)->tag == V_LAM) return ev_beta(f, y, n, fr, lv);
    u32 proofs = _bzhi_u32(proofs_of(f), n);
    args_values(x, y, n, fr, lv, proofs);
    const Val GS *h = V(f);
    if (h->tag == V_APP) return join(f, x, n);
    if (h->tag == V_CONST && h->a == G.env.succ && n == 1 && V(x[0])->tag == V_NAT) return nat_succ(x[0]);
    return made_of(f, x, n, proofs);
}
NOINLINE u32 (ev_direct)(u32 e, const u32 *fr, u32 lv) {
    ENTER_PART();
    u32 y[2 * LANES], x[LANES + 8];
    u64 h = e, i;
    put_lanes(y + LANES, all_lanes(0));
    /* Each number of arguments has its own way out, so that nothing is counted. */
#define ONE_MORE(k) y[LANES - (k)] = app_arg(h); h = app_fn(h); if (E(h)->tag != E_APP) { i = LANES - (k); goto all; }
    ONE_MORE(1) ONE_MORE(2) ONE_MORE(3) ONE_MORE(4) ONE_MORE(5) ONE_MORE(6) ONE_MORE(7) ONE_MORE(8)
#if WIDE
    ONE_MORE(9) ONE_MORE(10) ONE_MORE(11) ONE_MORE(12) ONE_MORE(13) ONE_MORE(14) ONE_MORE(15) ONE_MORE(16)
#endif
#undef ONE_MORE
    i = make_spine(e); /* they are more than are done here */
#if WIDE
    return ev_spine(i, e, fr, lv);
#else
    return ev_spine(e, fr, lv, SP(i));
#endif
all:;
    u32 n = LANES - i, f = 0;
    if (likely(E(h)->tag == E_CONST)) {
        if (E(h)->flags & HAS_PARAM) f = atom_in(h, lv);
        else {
            f = SIDE_OF(h);
            if (unlikely(!f)) f = atom_new(h, 0);
        }
    } else f = E(h)->tag == E_BVAR ? read_var(fr, E(h)->a) : ev(h, fr, lv);
    /* Before the arguments, as this says whether all of them are needed. Then it is no lambda or application either. */
    if (unlikely(!(V(f)->flags & F_USUAL))) return ev_unusual(f, y + i, n, fr, lv);
    args_values(x, y + i, n, fr, lv, 0);
    return intern(head_pair(_mm_cvtsi32_si128(app_first[n]), f), x, n);
}
INLINE u32 (ev_app_at)(u32 id, u32 e, const u32 *fr, u32 lv) {
    COUNT(1, 1);
    if (unlikely(id <= ONCE_BEFORE)) {
        if (!id) { save_side(e, ONCE_BEFORE); return ev_direct(e, fr, lv); }
        id = make_spine(e);
    }
#if WIDE
    return ev_spine(id, e, fr, lv);
#else
    const Spine GS *s = SP(id);
    return !(s->kind & 1) ? ev_flat(e, fr, lv, s) : ev_spine(e, fr, lv, s);
#endif
}
static PN u32 (ev_app)(u32 e, const u32 *fr, u32 lv) { return ev_app_at(SIDE_OF(e), e, fr, lv); }

/* What several workers may find and write at once. It is the same for all of them. */
#ifdef HC2_THREADS
#define KNOWN(x) __atomic_load_n(&(x), __ATOMIC_RELAXED)
#define NOTE(x, v) __atomic_store_n(&(x), v, __ATOMIC_RELAXED)
#else
#define KNOWN(x) (x)
#define NOTE(x, v) ((x) = (v))
#endif
/* A field, if the structure is there already. */
INLINE u32 ctor_field(u32 v, u32 ind, u32 i) {
    const Val GS *s = V(v);
    if (s->tag != V_APP || V(s->a)->tag != V_CONST) return 0;
    const Decl *d = &G.env.decls[V(s->a)->a];
    if (d->kind != K_CTOR || d->ctor.ind != ind || i >= d->ctor.nf || s->n != d->ctor.np + d->ctor.nf) return 0;
    return s->x[d->ctor.np + i];
}

NOINLINE u32 (ev_constant)(const Expr *n, const u32 *fr, u32 lv, u32 dom);
COLD u32 (wide_closure)(const Expr *n, const u32 *fr, u32 lv, u32 dom) {
    u32 *buf = BIG.long_vals; /* too large for the stack; nothing below calls this again */
    u32 body = E(n->d)->c;
    if (STREAM_ODD_LET(E(body), E(body)->info)) {
        u64 mb = E(body)->info & REST;
        if (!(mb & 1) && likely(G.second != NONE)) return ev_constant(n, fr, lv, dom);
        _mm256_storeu_si256((__m256i *)buf, _mm256_setzero_si256());
        u64 m = mb >> 1;
        u32 k = m ? gather(buf, fr, m) : 0;
        _mm256_storeu_si256((__m256i *)(buf + k), _mm256_setzero_si256());
        return intern(head_words(n->tag == E_LAM ? V_LAM : V_PI, k, dom, body, E(body)->flags & HAS_PARAM ? lv : 0), buf, k);
    }
    const Sup *s = support(body);
    if (!s) return 0;
    /* Variable i of the body is i - 1 here. Variable 0 is not in the frame: the word before that may be anything. */
    u32 own = s->bits[0] & 1, k = s->count - own;
    if (likely(k)) take_vars(buf, fr - 1, vars_of(s) + own, k);
    store8(buf + k, _mm256_setzero_si256());
    return intern(head_words(n->tag == E_LAM ? V_LAM : V_PI, k, dom, body, E(body)->flags & HAS_PARAM ? lv : 0), buf, k);
}

/* The value of `e`, which is the body of a binder or a part of it, and does not read what the binder is for. Its callers
   (ev_constant, ev_eta) are NOINLINE and checked by HC2_FRAMES in build_optimized.py so each has its own stack frame. */
INLINE u32 without_binder(u32 e, const u32 *fr, u32 lv) {
    const Expr *n = E(e);
    if (n->tag == E_BVAR) return read_var(fr, n->a - 1);
    u32 *sb = G.fsp;
    fr = push(fr, 0, n->info, e);
    if (!frame_fits(fr, n->info)) return stop(S_FRAME);
    u32 v = ev(e, fr, lv);
    G.fsp = sb;
    return v;
}
/* A function type or lambda that does not read its argument: the closure over the value of its body, with the variable that
   reads this as its body. So it is one value however the text of the body is written, and `inst` has nothing to
   evaluate. For a type that value is in `delta` as well, where infer_spine looks. */
NOINLINE u32 (ev_constant)(const Expr *n, const u32 *fr, u32 lv, u32 dom) {
    u32 v = without_binder(n->c, fr, lv);
    u32 r = SURE(intern_few(head_words(n->tag ^ 3, 1, dom, G.second, 0), _mm256_zextsi128_si256(_mm_cvtsi32_si128(v)), 1, 0, 0, 0));
    Val GS *t = V(r);
    if (n->tag == E_PI && !KNOWN(t->delta)) NOTE(t->delta, v);
    return r;
}
/* The value of f for fun x => f x, where f does not read x. */
NOINLINE u32 (ev_eta)(u32 f, const u32 *fr, u32 lv) { return without_binder(f, fr, lv); }
static PN u32 (ev_miss)(u32 e, const u32 *fr, u32 lv) { return miss_of(e, fr, lv); }
INLINE u32 miss_of(u32 e, const u32 *fr, u32 lv) {
    const Expr *n = E(e);
    ENTER_PART();
    COUNT(2, 1);
    if (n->tag == E_LAM || n->tag == E_PI) {
        u32 dom = ev(n->b, fr, lv);
        const Expr *b = E(n->c);
        if (unlikely(b->info & OVER)) return wide_closure(n, fr, lv, dom);
        _Static_assert((E_LAM ^ 3) == V_LAM && (E_PI ^ 3) == V_PI, "the tag");
        if (!(b->info & 1)) { if (likely(G.second != NONE)) return ev_constant(n, fr, lv, dom); }
        else if (n->tag == E_LAM && b->tag == E_APP && !(E(b->a)->info & 1) && E(b->b)->tag == E_BVAR) { /* the variable is the binder's: something reads that */
            u32 f = ev_eta(b->a, fr, lv);
            if (f != ERASED) return f; /* a lambda has a type, and that does not say one */
        }
#if WIDE
        /* Nearly all: the values are among the 16 nearest, and at most 8. Without a way through memory. */
        if (likely(b->info < 1 << 17)) {
            u32 near = (u32)b->info >> 1, count = __builtin_popcount(near);
            if (likely(count <= 8)) {
                __m256i x = _mm512_castsi512_si256(_mm512_maskz_compress_epi32((__mmask16)near, _mm512_loadu_si512(fr)));
                __m128i h = _mm_cvtsi32_si128((count << 16) + (n->tag ^ 3));
                Head whole = HEAD(h);
                __asm__("vpinsrd $1, %1, %x0, %x0" : "+x"(whole) : "r"(dom)); /* see lv_and_term and HEAD_BY */
                __asm__("vpinsrd $2, %1, %x0, %x0" : "+x"(whole) : "m"(E(n->d)->c));
                __asm__("vpinsrd $3, %1, %x0, %x0" : "+x"(whole) : "r"(b->flags & HAS_PARAM ? lv : 0));
                return intern_few(whole, x, count, 0, 0, 0);
            }
        }
#endif
        u32 buf[96];
        _mm256_storeu_si256((__m256i *)buf, _mm256_setzero_si256());
        u64 m = b->info >> 1;
        u32 k = m ? gather(buf, fr, m) : 0;
        _mm256_storeu_si256((__m256i *)(buf + k), _mm256_setzero_si256());
        /* The first copy of the body reads the same values in the same order. */
        return intern(head_words(n->tag == E_LAM ? V_LAM : V_PI, k, dom, E(n->d)->c, b->flags & HAS_PARAM ? lv : 0), buf, k);
    }
    if (n->tag == E_LET) {
        const Expr *b = E(n->d);
        u32 x = 0;
        if ((b->info & 1) && !(x = ev(n->c, fr, lv))) return 0;
        u32 *sb = G.fsp;
        fr = push(fr, x, b->info, n->d);
        u32 r = frame_fits(fr, b->info) ? ev_top(n->d, fr, lv) : stop(S_FRAME);
        G.fsp = sb;
        return r;
    }
    if (n->tag == E_PROJ) {
        u32 v = ev_top(n->c, fr, lv);
        u32 d = n->a < G.env.nnames ? G.env.by_name[n->a] : NONE;
        if (d >= G.visible) return stop(S_VISIBLE);
        u32 r = ctor_field(v, d, n->b);
        return r ? r : field_apart(v, d, n->b);
    }
    return stop(S_KIND);
}

/* The body of the PI or LAM f for x. */
NOINLINE u32 (inst)(u32 f, u32 x) {
    const Val GS *v = V(f);
    if (v->b == G.second) return v->x[0];
    u64 mb = E(v->b)->info;
    u32 *sb = G.fsp, *g = open_frame(v, v->b, mb);
    if (!frame_fits(g, mb)) return stop(S_FRAME);
    *--g = x;
    G.fsp = g;
    u32 r = ev(v->b, g, v->c);
    G.fsp = sb;
    return r;
}

/* What is under the binders of v, a LAM or PI as `tag` says, for the first of the n values, as many as it takes: `used`. */
INLINE u32 under(const Val GS *v, int tag, const u32 *x, u32 n, u32 *used) {
    u32 body = v->b, *sb = G.fsp, i = 0;
    u32 *g = open_frame(v, body, E(body)->info);
    if (!frame_room(g)) return stop(S_FRAME);
    for (;;) {
        *--g = x[i++];
        if (i == n || E(body)->tag != tag || (E(E(body)->c)->info & OVER)) break;
        body = E(body)->c;
    }
    G.fsp = g;
    u32 r = tag == E_LAM ? ev_top(body, g, v->c) : ev(body, g, v->c);
    G.fsp = sb;
    *used = i;
    return r;
}
/* f applied to values. */
static PN u32 (apply)(u32 f, const u32 *x, u32 n) {
    ENTER();
    for (u32 i; n; x += i, n -= i) {
        const Val GS *v = V(f);
        if (v->tag != V_LAM) {
            if (v->tag == V_CONST && v->a == G.env.succ && n == 1 && V(x[0])->tag == V_NAT) return nat_succ(x[0]);
            return v->tag == V_APP ? join(f, x, n) : join_bare(f, x, n);
        }
        f = under(v, E_LAM, x, n, &i);
    }
    return f;
}

/* Whether a value has a local. */
static PN int is_open(u32 v) {
    Val GS *n = V(v);
    u32 flags = *(const volatile u8 GS *)&n->flags; /* once, as another worker may write them */
    if (flags & F_KNOWN) return flags & F_OPEN;
    if (no_step() || no_stack()) return 1;
    int r = n->tag == V_LOCAL || n->tag == V_PROOF; /* the proof may have one */
    if (n->tag == V_APP || n->tag == V_PI || n->tag == V_LAM || n->tag == V_PIL) r = is_open(n->a);
    if (n->tag == V_PIL && !r) r = is_open(n->b);
    if (n->tag == V_PROJ) r = is_open(n->c);
    if (n->tag == V_APP || n->tag == V_PI || n->tag == V_LAM)
        for (u32 i = 0; i < n->n && !r; i++) if (n->x[i]) r = is_open(n->x[i]);
    if (G.steps < 0) return 1;
    n->flags |= F_KNOWN | (r ? F_OPEN : 0);
    return r;
}

/* ---- Types of values that are known to be well typed */
#define IS_PI(t) ((t) == V_PI || (t) == V_PIL)

/* The type of something of type t applied to values. */
NOINLINE u32 (inst_pis)(u32 t, const u32 *x, u32 n) {
    while (n) {
        const Val GS *v = V(t);
        if (!IS_PI(v->tag)) {
            if (!(t = whnf(t))) return 0;
            v = V(t);
            if (!IS_PI(v->tag)) return stop(S_TYPE);
        }
        if (v->tag == V_PIL) {
            u32 b = inst(v->b, x[0]);
            if (!b || !(t = type_of(b))) return 0;
            x++; n--;
            continue;
        }
        u32 i;
        t = under(v, E_PI, x, n, &i);
        x += i;
        n -= i;
    }
    return t;
}

INLINE u32 (as_sort)(u32 t) {
    if (unlikely(V(t)->tag != V_SORT)) {
        if (!(t = whnf(t))) return 0;
        if (V(t)->tag != V_SORT) return stop(S_TYPE);
    }
    return V(t)->a;
}
static PN u32 (sort_of)(u32 v) { u32 t = type_of(v); return t ? as_sort(t) : 0; }
static PN int is_prop(u32 t) {
    if (V(t)->tag == V_SORT) return 0;
    u32 k = type_of(t);
    if (!k || !(k = whnf(k))) return 0;
    return V(k)->tag == V_SORT && V(k)->a == L0;
}
/* The local of a binder of type ty that is about to be entered: whoever asks counts `scope` up. Its number is
   how many of the open binders have that type, so that a term gets the same local whatever is around it. */
static PN u32 (mk_local)(u32 ty) {
    u32 n = G.scope, id = 0;
    if (unlikely(n >= SCOPES)) return stop(S_WIDE);
    /* From the innermost one outwards. The last vector may reach into the words before them, and no type is 0. */
    Lane want = all_lanes(ty);
    int64_t i = n; /* of `open`, so LANES less than which binder it is */
    do {
#if WIDE
        u32 same = _mm512_cmpeq_epi32_mask(*(const __m512i_u *)(G.open + i), want);
#else
        u32 same = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(*(const __m256i_u *)(G.open + i), want)));
#endif
        i -= LANES;
        if (same) { id = G.number[i + 31 - __builtin_clz(same)] + 1; break; }
    } while (i > 0);
    u32 x = mk(V_LOCAL, id, ty, 0);
    if (likely(x)) V(x)->ty = ty;
    G.open[LANES + n] = ty;
    G.number[n] = id;
    return x;
}
/* What a PI, PIL or LAM is for a local, and whether that depends on it. */
INLINE int uses(const Val GS *v) { return v->tag == V_PIL || (E(v->b)->info & 1); }
static PN u32 (open_with)(u32 f, u32 x) {
    const Val GS *v = V(f);
    if (v->tag != V_PIL) return inst(f, x);
    u32 b = inst(v->b, x);
    return b ? type_of(b) : 0;
}
/* The head of a value, and how many arguments that has. */
INLINE Val GS *head_of(const Val GS *n) { return n->tag == V_APP ? V(n->a) : (Val GS *)n; }
INLINE u32 argc_of(const Val GS *n) { return n->tag == V_APP ? n->n : 0; }
INLINE u32 head_const(u32 v) { /* the declaration at the head, or NONE */
    const Val GS *n = head_of(V(v));
    return n->tag == V_CONST ? n->a : NONE;
}

/* The type of field i of v : st, if that projection is allowed. */
static PN u32 (proj_type)(u32 ind, u32 idx, u32 v, u32 st) {
    if (!(st = whnf(st))) return 0;
    const Val GS *n = V(st);
    u32 argc = argc_of(n);
    if (ind >= G.visible || head_const(st) != ind) return stop(S_TYPE);
    const Decl *d = &G.env.decls[ind];
    if (d->kind != K_IND || !(d->flags & D_PROJ) || argc != d->ind.np) return stop(S_TYPE);
    u32 c = d->ind.ctor;
    if (c >= G.visible) return stop(S_VISIBLE);
    const Decl *k = &G.env.decls[c];
    if (k->kind != K_CTOR || idx >= k->ctor.nf) return stop(S_TYPE);
    u32 of = type_of(st);
    if (!of || !(of = whnf(of))) return 0;
    if (V(of)->tag != V_SORT) return stop(S_TYPE);
    int prop = V(of)->a == L0;
    /* L0 is the only level that is 0 whatever the parameters are: any other has a constant or an atom, and no
       atom is 0 where all parameters are 1. */
    const Val GS *hd = head_of(n);
    u32 h = mk_const(c, FLAT(hd->x), hd->n);
    u32 t = h ? type_of(h) : 0;
    if (!t || !(t = inst_pis(t, FLAT(n->x), argc))) return 0;
    for (u32 i = 0;; i++) {
        if (!(t = whnf(t))) return 0;
        const Val GS *p = V(t);
        if (!IS_PI(p->tag)) return stop(S_TYPE);
        int used = uses(p);
        if (prop && (i == idx || used) && !is_prop(p->a)) return stop(S_TYPE);
        if (i == idx) return p->a;
        u32 x = 0;
        if (used) {
            x = ctor_field(v, ind, i);
            if (!x) x = mk_proj(ind, i, v);
        }
        if (!(t = open_with(t, x))) return 0;
    }
}

NOINLINE u32 (const_type)(u32 v) {
    Val GS *n = V(v);
    u32 lv = decl_lv(n);
    return ev(G.env.decls[n->a].type, no_words, lv);
}

static PN u32 (type_new)(u32 v) {
    Val GS *n = V(v);
    u32 t = 0;
    ENTER();
    COUNT(8, 1);
    switch (n->tag) {
    case V_APP: t = type_of(n->a); if (t) t = inst_pis(t, FLAT(n->x), n->n); break;
    case V_CONST: t = const_type(v); break;
    case V_SORT: { u32 l = lv_succ(n->a); t = l ? mk(V_SORT, l, 0, 0) : 0; break; }
    case V_PI: case V_PIL: {
        u32 l1 = sort_of(n->a), x = 0, b;
        int used = uses(n);
        if (used && !(x = mk_local(n->a))) return 0;
        G.scope += used;
        b = open_with(v, x);
        u32 l2 = b ? sort_of(b) : 0;
        G.scope -= used;
        u32 l = l2 ? lv_imax(l1, l2) : 0;
        t = l ? mk(V_SORT, l, 0, 0) : 0;
        break;
    }
    case V_LAM: t = mk(V_PIL, n->a, v, 0); break;
    case V_PROJ: { u32 st = type_of(n->c); t = st ? proj_type(n->a, n->b, n->c, st) : 0; break; }
    case V_NAT: t = mk_const(G.env.nat, no_words, 0); break;
    case V_STR: t = mk_const(G.env.string, no_words, 0); break;
    default: return stop(S_KIND);
    }
    if (t) n->ty = t;
    return t;
}

/* ---- Reduction. A step gives the next value, or NONE if there is none. */
/* Whether v, which has a local in it, comes out as a literal all the same. To find out may mean to count up to a
   large number before it gets stuck, so it has few steps, and what fails is remembered: in `failed`, where no
   comparison has the same value twice. One that is too large for a literal is a stop, as anywhere. */
#define LITERAL_STEPS 512
static PN __attribute__((noinline)) int open_literal(u32 v) {
    const Val GS *n = V(v);
    if (n->wh) return V(n->wh)->tag == V_NAT;
    if (n->tag != V_APP && n->tag != V_PROJ) return 0;
    u64 key = (u64)v << 32 | v, *known = &G.failed[key * 0x9e3779b97f4a7c15ull >> 48];
    if (*known == key) return 0;
    int64_t left = G.steps, given = left < LITERAL_STEPS ? left : LITERAL_STEPS;
    struct Catch c;
    if (TRY(c)) {
        G.steps = given;
        u32 r = whnf(v);
        TRIED(c);
        G.steps = left - (given - G.steps);
        return V(r)->tag == V_NAT;
    }
    G.steps = left - (given - G.steps);
    if (G.err != S_STEPS || G.steps < 0) stop(G.err);
    G.err = 0;
    *known = key;
    return 0;
}
/* The literal that v is once it is reduced, or NONE. */
static PN u32 (nat_value)(u32 v) {
    ENTER();
    if (V(v)->tag != V_NAT) {
        if (is_open(v) && !open_literal(v)) return NONE;
        if (!(v = whnf(v))) return 0;
    }
    const Val GS *n = V(v);
    if (n->tag == V_NAT) return v;
    if (n->tag == V_APP && n->n == 1 && V(n->a)->tag == V_CONST && V(n->a)->a == G.env.succ) {
        u32 r = nat_value(n->x[0]);
        return r && r != NONE ? nat_succ(r) : r;
    }
    return NONE;
}
COLD u32 open_text(u32 v);
NOINLINE u32 (nat_op)(u32 op, u32 a, u32 b) {
    ENTER();
    if (!(a = nat_value(a)) || a == NONE) return a;
    if (!(b = nat_value(b)) || b == NONE) return b;
    if (op == 7) return mk_const(a == b ? G.env.btrue : G.env.bfalse, no_words, 0); /* one id for each number */
    if (V(a)->n | V(b)->n) return big_op(op, a, b);
    u64 p = small(V(a)), q = small(V(b)), r = 0;
    switch (op) {
    case 1: if (__builtin_add_overflow(p, q, &r)) return big_op(op, a, b); break;
    case 2: r = p > q ? p - q : 0; break;
    case 3: if (__builtin_mul_overflow(p, q, &r)) return big_op(op, a, b); break;
    case 4: r = q ? p / q : 0; break;
    case 5: r = q ? p % q : p; break;
    case 6: while (q) { u64 t = p % q; p = q; q = t; } r = p; break;
    case 8: return mk_const(p <= q ? G.env.btrue : G.env.bfalse, no_words, 0);
    case 9: r = p & q; break;
    case 10: r = p | q; break;
    case 11: r = p ^ q; break;
    case 12: if (p && (q >= 64 || p > ~0ull >> q)) return big_op(op, a, b); r = p ? p << q : 0; break;
    case 13: r = q >= 64 ? 0 : p >> q; break;
    case 14:
        r = 1;
        if (p <= 1) { r = p == 1 || !q; break; }
        for (u64 i = 0; i < q; i++) if (__builtin_mul_overflow(r, p, &r)) return big_op(op, a, b);
        break;
    default: return NONE;
    }
    return mk_nat(r);
}

/* The type of what the recursor r decides by in the application n of hd, from the parameters and indices there: that is the type
   that it has in the declared type of r. Or NONE. */
static PN u32 major_type(const Decl *r, const Val GS *n, const Val GS *hd, u32 family) {
    u32 np = r->rec.np, ni = r->rec.nidx, us = G.env.decls[family].nparams_u, buf[BUF];
    /* The universes are those of the family, after one for what the recursor gives if that may be any. Auxiliary recursors
       of nested inductives have motives > 1 and parameters of the outer type, so decline them here. */
    if (r->rec.motives != 1 || hd->n < us || hd->n - us > 1 || np + ni > MOST_ARGS) return NONE;
    copy_args(buf, hd->x + hd->n - us, us);
    store8(buf + us, _mm256_setzero_si256());
    u32 h = mk_const(family, buf, us);
    copy_args(buf, n->x, np);
    copy_args(buf + np, n->x + np + r->rec.motives + r->rec.minors, ni);
    store8(buf + np + ni, _mm256_setzero_si256());
    return np + ni ? join_bare(h, buf, np + ni) : h;
}
/* The structure or proof `major` as an application of the one constructor of its family. rn is the application of the recursor rh to it. */
static PN u32 as_ctor(const Decl *r, u32 cd, u32 major, const Val GS *rn, const Val GS *rh) {
    const Decl *c = &G.env.decls[cd];
    if (c->kind != K_CTOR || c->ctor.ind >= G.visible) return NONE;
    const Decl *ind = &G.env.decls[c->ctor.ind];
    int k = (r->flags & D_K) && !c->ctor.nf, eta = ind->kind == K_IND && (ind->flags & D_ETA);
    if (!k && !eta) return NONE;
    u32 t = major == ERASED ? major_type(r, rn, rh, c->ctor.ind) : type_of(major);
    if (t == NONE) return NONE;
    if (!(t = whnf(t))) return 0;
    if (head_const(t) != c->ctor.ind) return NONE;
    const Val GS *n = V(t);
    u32 argc = argc_of(n), np = c->ctor.np;
    if (argc < np || np + c->ctor.nf > MOST_ARGS) return NONE;
    const Val GS *hd = head_of(n);
    u32 h = mk_const(cd, FLAT(hd->x), hd->n), buf[BUF];
    memset(buf, 0, sizeof buf);
    copy_args(buf, n->x, np);
    if (np & 7) store8(buf + np, _mm256_setzero_si256());
    if (k) {
        u32 v = np ? mk_app(h, buf, np) : h, vt = v ? type_of(v) : 0;
        if (compare(t, vt, 1)) return v;
    }
    if (!eta || argc != np) return NONE;
    if (!(r->flags & D_EXPANDS) && is_prop(t)) return NONE;
    /* Only what is itself a proof may be ERASED, or two things that are no proofs would be one value. */
    if (major == ERASED && (np + c->ctor.nf > 56 || _bzhi_u64(~PROOFS(mask_of(cd)) >> np, c->ctor.nf))) return NONE;
    for (u32 i = 0; i < c->ctor.nf; i++) buf[np + i] = mk_proj(c->ctor.ind, i, major);
    return np + c->ctor.nf ? mk_app(h, buf, np + c->ctor.nf) : h;
}

/* Puts n values before the frame g, the first one farthest. Up to 7 words more are written before them. */
INLINE u32 *push_args(u32 *g, const u32 GS *x, u32 n) {
    const __m256i back = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (u32 i = 0; i < n; i += 8) store8(g - i - 8, _mm256_permutevar8x32_epi32(gload8(x + i), back));
    return g - n;
}

/* What is under the k lambdas that a rule begins with, or NONE if it has fewer or one reads too much. */
COLD u32 rule_new(u32 i, u32 k) {
    u32 e = G.env.rules[i].rhs;
    while (k && E(e)->tag == E_LAM && !(E(E(e)->c)->info & OVER)) { e = E(e)->c; k--; }
    return G.rule_bodies[i] = k ? NONE : e;
}
INLINE u32 rule_body(u32 i, u32 k) { u32 e = G.rule_bodies[i]; return likely(e) ? e : rule_new(i, k); }

/* The value of a rule applied to the arguments of n before argument `at`, the fields of `major` and what is after it. */
NOINLINE u32 (rule_applied)(const Rule *rule, const Val GS *n, u32 at, u32 prefix, u32 major, const Decl *c, u32 lv) {
    const Val GS *m = V(major);
    u32 rhs = ev(rule->rhs, no_words, lv), nf = c->ctor.nf, buf[BUF];
    copy_args(buf, n->x, prefix);
    if (m->tag == V_NAT) { if (nf && !(buf[prefix] = nat_pred(major))) return 0; }
    else copy_args(buf + prefix, m->x + c->ctor.np, nf);
    copy_args(buf + prefix + nf, n->x + at + 1, n->n - at - 1);
    return apply(rhs, buf, prefix + nf + n->n - at - 1);
}

NOINLINE u32 (iota)(const Val GS *n, Val GS *hd) {
    const Decl *r = &G.env.decls[hd->a];
    u32 prefix = r->rec.np + r->rec.motives + r->rec.minors, at = prefix + r->rec.nidx;
    if (n->n <= at) return NONE;
    u32 major = n->x[at];
    const Rule *rules = G.env.rules + r->rec.rules;
    /* With one rule K and eta come before a definition in it is unfolded: a proof may take very long. */
    if (r->rec.nrules == 1) {
        if (!(major = whnf_core(major))) return 0;
        if (head_const(major) != rules[0].ctor) {
            if (rules[0].ctor >= G.visible) return NONE;
            u32 alt = as_ctor(r, rules[0].ctor, major, n, hd);
            if (alt != NONE) major = alt;
        }
    }
    if (!(major = whnf(major))) return 0;
    if (unlikely(V(major)->tag == V_STR)) {
        u32 o = open_text(major);
        if (o != NONE) major = o;
    }
    const Val GS *m = V(major);
    u32 ctor;
    if (m->tag == V_NAT) ctor = is_zero(m) ? G.env.zero : G.env.succ;
    else ctor = head_const(major);
    if (ctor >= G.visible) return NONE;
    u32 j = 0;
    while (j < r->rec.nrules && rules[j].ctor != ctor) j++;
    if (j == r->rec.nrules) return NONE;
    const Decl *c = &G.env.decls[ctor];
    if (c->kind != K_CTOR || c->ctor.nf != rules[j].nf) return NONE;
    u32 argc = m->tag == V_APP ? m->n : m->tag == V_NAT ? c->ctor.nf : 0;
    if (argc != c->ctor.np + c->ctor.nf) return NONE;
    u32 total = prefix + c->ctor.nf + (n->n - at - 1);
    if (total > MOST_ARGS) return stop(S_WIDE);
    u32 lv = decl_lv(hd);
    u32 body = rule_body(r->rec.rules + j, prefix + c->ctor.nf);
    if (likely(body != NONE)) {
        /* As in cases_step, without a value for the rule and its application. */
        u32 nf = c->ctor.nf, more = n->n - at - 1, p, *sb = G.fsp, *g = push_args(sb, n->x, prefix);
        if (m->tag != V_NAT) g = push_args(g, m->x + c->ctor.np, nf);
        else if (nf) { if (nf != 1) return NONE; p = nat_pred(major); *--g = p; }
        if (!frame_room(g - 16)) return stop(S_FRAME);
        G.fsp = g;
        u32 v = ev_top(body, g, lv);
        G.fsp = sb;
        if (unlikely(more)) v = apply(v, FLAT(n->x + at + 1), more);
#ifdef HC2_VERIFY /* for tests: it is what the rule gives when it is applied */
        if (rule_applied(rules + j, n, at, prefix, major, c, lv) != v) abort();
#endif
        return v;
    }
    return rule_applied(rules + j, n, at, prefix, major, c, lv);
}

/* ---- Definitions of a simple form, by declaration. All of them are `fun x1 .. xk => body`.
   PROJ: x_i.idx, a the structure and b the index. CTOR: a constructor's application under c lets, a the
   structure, b how many fields, d where their terms are in the pool, then those of the lets, the last first.
   CASES: what a recursor's application gives that has no hypotheses in its arms, or a match on that. x_i is
   what decides, a the recursor and d where the pool has for each rule its term and how many hypotheses
   that has as variables, none of which it reads.
   ARG: x_i itself, as for `id` and `autoParam`: one_way_up makes that of an application to k values. */
enum { FN_PLAIN = 1, FN_PROJ, FN_CTOR, FN_CASES, FN_ARG }; /* 0: nobody has asked yet */
#define POOL (1u << 22)
typedef struct Fn Fn;

/* Which argument of the recursor a rule applies to the fields, and to how many hypotheses after them. */
static PN int rule_shape(const Decl *r, const Rule *rule, u32 *arg, u32 *ihs) {
    u32 binders = r->rec.np + r->rec.motives + r->rec.minors + rule->nf, e = rule->rhs, argc = 0;
    for (u32 i = 0; i < binders; i++) { if (E(e)->tag != E_LAM) return 0; e = E(e)->c; }
    u32 h = e;
    for (; E(h)->tag == E_APP; h = E(h)->a) argc++;
    if (E(h)->tag != E_BVAR || E(h)->a >= binders || argc < rule->nf) return 0;
    u32 at = binders - 1 - E(h)->a;
    if (at < r->rec.np + r->rec.motives || at >= binders - rule->nf) return 0;
    for (u32 i = argc; i-- > 0; e = E(e)->a)
        if (i < rule->nf && (E(E(e)->b)->tag != E_BVAR || E(E(e)->b)->a != rule->nf - 1 - i)) return 0;
    *arg = at;
    *ihs = argc - rule->nf;
    return 1;
}

/* f, `fun x1 .. xk => head a1 .. an`, as a CASES if its head is one or a recursor. args has the last first. */
static PN int as_cases(Fn *f, u32 hd, const u32 *args, u32 n, u32 k) {
    const Decl *h = &G.env.decls[hd];
    u32 base = G.npool, rec, major;
    const Fn *g = 0;
    if (h->kind == K_REC) {
        if (n != h->rec.np + h->rec.motives + h->rec.minors + h->rec.nidx + 1) return 0;
        rec = hd;
        major = args[0];
    } else {
        g = &G.fns[hd];
        if (g->kind != FN_CASES || g->k != n) return 0;
        rec = g->a;
        major = args[n - 1 - g->i];
    }
    if (E(major)->tag != E_BVAR || E(major)->a >= k) return 0;
    const Decl *r = &G.env.decls[rec];
    if (base + 2 * (u64)r->rec.nrules > POOL) return 0;
    for (u32 j = 0; j < r->rec.nrules; j++) {
        const Rule *rule = &G.env.rules[r->rec.rules + j];
        u32 nf = rule->nf, body, ihs = 0;
        if (nf > 60) return 0;
        if (!g) {
            u32 at;
            if (!rule_shape(r, rule, &at, &ihs) || ihs > 60) return 0;
            body = args[n - 1 - at];
        } else {
            /* The arm must be a parameter of g applied to the fields. */
            u32 e = G.pool[g->d + 2 * j], under = G.pool[g->d + 2 * j + 1];
            for (u32 i = 0; i < nf; i++, e = E(e)->a)
                if (E(e)->tag != E_APP || E(E(e)->b)->tag != E_BVAR || E(E(e)->b)->a != under + i) return 0;
            if (E(e)->tag != E_BVAR || E(e)->a < nf + under || E(e)->a - nf - under >= n) return 0;
            body = args[E(e)->a - nf - under];
        }
        if (k + nf + ihs > 61) return 0;
        for (u32 i = 0; i < nf + ihs; i++) { if (E(body)->tag != E_LAM) return 0; body = E(body)->c; }
        if (stream_info(E(body)) & (OVER | ((1ull << ihs) - 1))) return 0;
        G.pool[base + 2 * j] = body;
        G.pool[base + 2 * j + 1] = ihs;
    }
    f->kind = FN_CASES;
    f->i = k - 1 - E(major)->a;
    f->a = rec;
    f->d = base;
    G.npool = base + 2 * r->rec.nrules;
    return 1;
}

COLD void fn_new(u32 d, u32 depth) {
    const Decl *k = &G.env.decls[d];
    Fn *f = &G.fns[d];
    f->kind = FN_PLAIN; /* with no lambda that says nothing false for whoever asks in the meantime */
    if (k->kind != K_DEF && k->kind != K_THM) return;
    u32 e = k->value, n = 0;
    if (stream_info(E(e))) return;
    while (n < 60 && E(e)->tag == E_LAM && !(stream_info(E(E(e)->c)) & OVER)) { e = E(e)->c; n++; }
    f->k = n;
    f->body = e;
    if (E(e)->tag == E_LAM || k->kind != K_DEF) return;
    if (E(e)->tag == E_PROJ) {
        const Expr *x = E(E(e)->c);
        u32 ind = E(e)->a < G.env.nnames ? G.env.by_name[E(e)->a] : NONE;
        if (x->tag == E_BVAR && x->a < n && ind != NONE) {
            f->kind = FN_PROJ;
            f->i = n - 1 - x->a;
            f->a = ind;
            f->b = E(e)->b;
            /* Whether the last argument is that, an instance, and the field a structure too. */
            u32 t = k->type, i = 0, of_class = 0;
            for (; i < n && E(t)->tag == E_PI; i++, t = E(t)->c) of_class = i == f->i && (E(t)->flags & BINDER) == BY_INSTANCE;
            while (E(t)->tag == E_APP) t = E(t)->a;
            u32 c = of_class && i == n && E(t)->tag == E_CONST && E(t)->a < G.env.nnames ? G.env.by_name[E(t)->a] : NONE;
            f->up = c != NONE && G.env.decls[c].kind == K_IND && (G.env.decls[c].flags & D_ETA);
        }
        return;
    }
    if (E(e)->tag == E_BVAR) { f->kind = FN_ARG; f->i = n - 1 - E(e)->a; return; }
    u32 lets = 0, let = e;
    while (E(e)->tag == E_LET && lets < 60) { e = E(e)->d; lets++; }
    u32 argc = 0, h = e, args[64];
    for (; E(h)->tag == E_APP; h = E(h)->a) { if (argc < 64) args[argc] = E(h)->b; argc++; }
    if (E(h)->tag != E_CONST || !argc || argc > 64 || E(h)->a >= G.env.nnames) return;
    u32 hd = G.env.by_name[E(h)->a];
    if (hd == NONE) return;
    const Decl *c = &G.env.decls[hd];
    if (c->kind == K_CTOR) {
        if (argc != c->ctor.np + c->ctor.nf || n + lets > 61 || G.npool + 128 > POOL) return;
        f->kind = FN_CTOR;
        f->a = c->ctor.ind;
        f->b = c->ctor.nf;
        f->c = lets;
        f->d = G.npool;
        for (u32 i = 0; i < c->ctor.nf; i++) G.pool[G.npool++] = args[c->ctor.nf - 1 - i];
        G.npool += lets;
        for (u32 i = 1; i <= lets; i++, let = E(let)->d) G.pool[G.npool - i] = E(let)->c;
        return;
    }
    if (lets || depth > 100) return;
    if (c->kind == K_DEF && !G.fns[hd].kind) fn_new(hd, depth + 1);
    if (c->kind == K_DEF || c->kind == K_REC) as_cases(f, hd, args, argc, n);
}
INLINE const Fn *fn_of(u32 d) { Fn *f = &G.fns[d]; if (unlikely(!f->kind)) fn_new(d, 0); return f; }

/* Field idx of a definition applied to arguments whose body is a constructor's application, without its
   other fields. NONE if it is something else. */
static PN u32 (direct_field)(u32 v, u32 ind, u32 idx) {
    const Val GS *n = V(v);
    Val GS *h = head_of(n);
    u32 argc = argc_of(n);
    if (h->tag != V_CONST) return NONE;
    const Fn *f = fn_of(h->a);
    if (f->kind != FN_CTOR || f->k != argc || f->a != ind || idx >= f->b) return NONE;
    u32 t = G.pool[f->d + idx], lets = f->c;
    u64 m = stream_info(E(t));
    if (m & OVER) return NONE;
    const u32 *let = G.pool + f->d + f->b;
    for (u32 i = 0; i < lets; i++) if (m >> i & 1) {
        u64 r = stream_info(E(let[i]));
        if (r & OVER) return NONE;
        m |= r << (i + 1);
    }
    u32 lv = decl_lv(h);
    u32 *sb = G.fsp, *g = push_args(sb, n->x, argc);
    if (!frame_room(g - 80)) return stop(S_FRAME);
    G.fsp = g;
    for (u32 i = lets; i-- > 0;) {
        u32 x = 0;
        if ((m >> i & 1) && !(x = ev(let[i], g, lv))) { G.fsp = sb; return 0; }
        *--g = x;
        G.fsp = g;
    }
    u32 r = ev_top(t, g, lv);
    G.fsp = sb;
    return r;
}

/* The list of the characters of a text (from its UTF-8, which the reader has checked) or of its bytes. */
COLD u32 text_list(u32 text, u32 elem, u32 of, int chars) {
    if (text >= G.env.ntexts) return stop(S_KIND);
#ifdef HC2_THREADS
    const u32 *base = S.streaming ? S.st_text_data : G.env.texts;
#else
    const u32 *base = G.env.texts;
#endif
    const u32 *p = base + G.env.texts[text];
    const u8 *t = (const u8 *)(p + 1);
    u32 us[8] = {L0}, x[8] = {mk_const(elem, no_words, 0)}, f = mk_const(of, no_words, 0);
    u32 cons = mk_const(G.env.cons, us, 1), r = mk_const(G.env.nil, us, 1);
    r = apply(r, x, 1);
    for (u32 i = *p; i > 0;) {
        u32 c = t[--i];
        if (chars && c >= 128) {
            u32 by = 0;
            if (c >= 192) return stop(S_KIND);
            for (c &= 63; i && (t[i - 1] & 0xc0) == 0x80 && by < 12; ) c |= (u32)(t[--i] & 63) << (by += 6);
            if (!i) return stop(S_KIND);
            u32 first = t[--i];
            by += 6;
            if (by == 6 ? first >> 5 != 6 : by == 12 ? first >> 4 != 14 : first >> 3 != 30) return stop(S_KIND);
            c |= (first & (0x7f >> (by / 6 + 1))) << by;
        }
        if (no_step()) return stop(S_STEPS);
        u32 k[8] = {mk_nat(c)};
        x[1] = k[0] ? apply(f, k, 1) : 0;
        x[2] = r;
        if (!x[1] || !(r = apply(cons, x, 3))) return 0;
    }
    return r;
}
/* A text as `String.ofList` of its characters, reduced; NONE where strings hold bytes, for there they are not equal
   to that by definition. */
COLD u32 open_text(u32 v) {
    if (G.env.modern) return NONE;
    u32 l[8] = {text_list(V(v)->a, G.env.chr, G.env.chr_of, 1)}, f = l[0] ? mk_const(G.env.of_list, no_words, 0) : 0;
    u32 r = f ? apply(f, l, 1) : 0;
    return r ? whnf(r) : 0;
}
/* Where strings hold bytes, the first field of a text: `ByteArray.mk (Array.mk UInt8 [UInt8.ofNat b, ..])`. */
COLD u32 text_bytes(u32 v) {
    if (G.env.byte_of == NONE || G.env.bytes_mk == NONE) return NONE;
    u32 us[8] = {L0}, x[8] = {mk_const(G.env.byte, no_words, 0), text_list(V(v)->a, G.env.byte, G.env.byte_of, 0)}, y[8] = {0};
    u32 f = x[0] && x[1] ? mk_const(G.env.array_mk, us, 1) : 0, g = f ? mk_const(G.env.bytes_mk, no_words, 0) : 0;
    if (!g || !(y[0] = apply(f, x, 2))) return 0;
    return apply(g, y, 1);
}

/* Field idx of the structure s, or NONE. */
static PN u32 (proj_step)(u32 s0, u32 ind, u32 idx) {
    u32 s = whnf_core(s0);
    for (;;) {
        const Val GS *n = V(s);
        if (n->wh) { s = n->wh; break; }
        if (n->tag != V_APP && n->tag != V_CONST) break;
        if (!n->delta) { u32 f = direct_field(s, ind, idx); if (f != NONE) return f; }
        u32 u = unfold(s);
        if (u == NONE) break;
        if (no_step()) return stop(S_STEPS);
        s = whnf_core(u);
    }
    V(s0)->wh = s;
    V(s)->wh = s;
    if (unlikely(V(s)->tag == V_STR)) {
        if (G.env.modern) return ind == G.env.string && !idx ? text_bytes(s) : NONE;
        if (!(s = open_text(s))) return 0;
    }
    u32 r = ctor_field(s, ind, idx);
    return r ? r : NONE;
}

/* `fun x1 .. xm => g x1 .. xm`, where g reads none of these, is g when m arguments follow. */
static PN u32 eta_head(u32 lam, u32 rest, u32 *need) {
    const Val GS *v = V(lam);
    u32 e = v->b, m = 1;
    u64 mb = stream_info(E(e));
    *need = 0;
    if (mb & OVER) return lam;
    for (; E(e)->tag == E_LAM; e = E(e)->c) m++;
    if (m > rest || m > 16) return lam;
    for (u32 j = 0; j < m; j++, e = E(e)->a)
        if (E(e)->tag != E_APP || E(E(e)->b)->tag != E_BVAR || E(E(e)->b)->a != j) return lam;
    if (stream_info(E(e)) & (OVER | ((1ull << m) - 1))) return lam;
    u32 *sb = G.fsp, *g = new_frame(v->x, mb >> 1);
    if (!frame_room(g)) return stop(S_FRAME);
    /* Under the m binders the numbers are m higher. */
    G.fsp = g -= m;
    memset(g, 0, 4 * m);
    u32 r = ev(e, g, v->c);
    G.fsp = sb;
    *need = m;
    return r;
}

/* The same as proj_step for a structure that `rest` more arguments will follow. While the field is itself
   such a function applied to a structure that gives up its field, that takes its place:
   `HMul.hMul (instHMul i)` ends where `Mul.mul i` does. `need`: how many arguments must follow. */
static PN __attribute__((noinline)) u32 (field_new)(u32 s, u32 ind, u32 idx, u32 rest, u32 *need, u64 key, struct Field OWN_GS *at);
static PN __attribute__((noinline)) u32 (field)(u32 s, u32 ind, u32 idx, u32 rest, u32 *need) {
    u64 key = (u64)s << 32 | ind;
    struct Field OWN_GS *at = (struct Field OWN_GS *)OWN_AT(FIELDS_AT) + (key * 0x9e3779b97f4a7c15ull >> (64 - FIELD_BITS) ^ (idx & 0xff));
    if (*(u64 OWN_GS *)at == key && at->idx == idx && at->need <= rest && rest <= at->most) {
#ifdef HC2_VERIFY /* for tests: what the table says is found once more */
        if (!(verifying & 2)) {
            verifying |= 2;
            struct Field was = {at->ind, at->s, at->val, at->idx, at->need, at->most};
            u32 nd = 0, again = field_new(s, ind, idx, rest, &nd, key, at);
            verifying &= ~2u;
            if (again != was.val || (again != NONE && nd != was.need)) abort();
            *need = nd;
            return again;
        }
#endif
        *need = at->need;
        return at->val;
    }
    return field_new(s, ind, idx, rest, need, key, at);
}
static PN __attribute__((noinline)) u32 (field_new)(u32 s, u32 ind, u32 idx, u32 rest, u32 *need, u64 key, struct Field OWN_GS *at) {
    ENTER();
    u32 f = proj_step(s, ind, idx), nd = 0;
    if (f != NONE) {
        if (V(f)->tag == V_LAM && !(f = eta_head(f, rest, &nd))) return 0;
        const Val GS *n = V(f);
        if (n->tag == V_APP && V(n->a)->tag == V_CONST) {
            const Fn *g = fn_of(V(n->a)->a);
            if (g->kind == FN_PROJ && g->k <= n->n) {
                u32 more = n->n - g->k, nd2;
                u32 r = field(n->x[g->i], g->a, g->b, more + rest, &nd2);
                if (r != NONE) {
                    if (nd2 > more + nd) nd = nd2 - more;
                    f = more ? apply(r, FLAT(n->x + g->k), more) : r;
                }
            }
        }
    }
    u32 most = f != NONE && V(f)->tag == V_LAM ? rest : 0xffff;
    if (likely(idx <= 0xff && nd <= 0xff)) { *(u64 OWN_GS *)at = key; at->val = f; at->idx = idx; at->need = nd; at->most = most; }
    *need = nd;
    return f;
}

/* From a class to one that it extends there are many ways, `Ring.toSemiring (CommRing.toRing i)` or
   `CommSemiring.toSemiring (CommRing.toCommSemiring i)`, and two terms that say the same differ in them more often than in
   anything else. So the value of such a projection is the field, if the structure gives it up: both ways end at one value,
   and there is nothing to compare. Here: whether the constant n is one, and these are all the arguments it takes. Nobody
   asks for the value of n then, so what `atom` would refuse is left to it. */
INLINE int names_up(const Expr *n, u32 args) {
    u32 d = n->a < G.env.nnames ? G.env.by_name[n->a] : NONE;
    if (d >= G.visible || G.env.decls[d].nparams_u != n->c) return 0;
    const Fn *g = fn_of(d);
    return g->up && g->k == args;
}
/* Whether the constant n gives one of its arguments. A record that says H_TERM asks one_way_up, whatever there are of these. */
INLINE int gives_argument(const Expr *n) {
    u32 d = n->a < G.env.nnames ? G.env.by_name[n->a] : NONE;
    return d < G.visible && fn_of(d)->kind == FN_ARG;
}
/* Field idx of the structure s, or what stands for it if s does not give it up. That is reduced then, and says so. */
INLINE u32 field_or_stuck(u32 s, u32 ind, u32 idx) {
    const Val GS *n = V(s), *h = head_of(n);
    u32 need, r;
    if (likely(h->tag == V_CONST) && G.env.decls[h->a].kind == K_CTOR && (r = ctor_field(s, ind, idx))) return r;
    if (s == ERASED) return s;
    if (h->tag != V_LOCAL && h->tag != V_PROOF && (n->wh != s || n->tag == V_STR) && (r = field(s, ind, idx, 0, &need)) != NONE) return r;
    r = mk(V_PROJ, ind, idx, s);
    V(r)->core = V(r)->wh = r;
    return r;
}
/* The same for a projection that the text has as such. */
static PN __attribute__((noinline)) u32 field_apart(u32 s, u32 ind, u32 idx) { return field_or_stuck(s, ind, idx); }
/* f applied to n values, which are followed by zeros, where f has no F_USUAL. That is so for one that takes proofs, which are
   ERASED here if they are not yet. */
static PN __attribute__((noinline)) u32 (one_way_up)(u32 f, const u32 *x, u32 n) {
    Val GS *h = V(f);
    if (f == ERASED) return f; /* what a proof gives for an argument is a proof */
    if (h->tag == V_CONST) {
        const Fn *g = fn_of(h->a);
        if (g->up) return n == g->k ? field_or_stuck(x[n - 1], g->a, g->b) : mk_app(f, x, n);
        if (g->kind == FN_ARG) return n < g->k ? mk_app(f, x, n) : n == g->k ? x[g->i] : apply(x[g->i], x + g->k, n - g->k);
        u64 proofs = proofs_of(f);
        if (proofs) {
            if (n < 64) proofs &= (1ull << n) - 1;
            if (!proofs || n > MOST_ARGS) return mk_app(f, x, n);
            u32 buf[BUF];
            copy(buf, x, n);
            store8(buf + n, _mm256_setzero_si256());
            for (; proofs; proofs &= proofs - 1) buf[__builtin_ctzll(proofs)] = ERASED;
            return mk_app(f, buf, n);
        }
        if (h->a == G.env.succ) return mk_app(f, x, n); /* see ev_unusual */
    }
    h->flags |= F_USUAL;
    return mk_app(f, x, n);
}
/* The same if those that `proofs` says are ERASED already, as nearly always when there are any. */
INLINE u32 (made_of)(u32 f, const u32 *x, u32 n, u64 proofs) {
    if (proofs) { const Fn *g = fn_of(V(f)->a); if (!g->up && g->kind != FN_ARG) return mk_app(f, x, n); }
    return one_way_up(f, x, n);
}
/* A record of such a projection. The arguments before the structure are for its type alone. */
NOINLINE u32 (ev_up)(const u32 *fr, u32 lv, const Spine GS *s) {
    ENTER_PART();
    u32 last = s->n - 1, at = s->pos[last], v = s->x[last];
    if (at & 0x80) v = fr[at & 15];
    else if (s->terms >> last & 1) v = ev(v, fr, lv);
    const Fn *g = fn_of(G.env.by_name[E(s->head)->a]);
    return field_or_stuck(v, g->a, g->b);
}

/* n, an application of a CASES definition, by the recursor's rule if what decides is a constructor, or NONE. */
static PN u32 (cases_step)(const Val GS *n, Val GS *hd, const Fn *f) {
    const Decl *r = &G.env.decls[f->a];
    const Rule *rules = G.env.rules + r->rec.rules;
    u32 major = n->x[f->i], j = 0;
    /* With one rule K and eta come before a definition in it is unfolded. */
    if (r->rec.nrules == 1) {
        if (!(major = whnf_core(major))) return 0;
        if (head_const(major) != rules[0].ctor) return NONE;
    }
    if (!(major = whnf(major))) return 0;
    const Val GS *m = V(major);
    u32 ctor;
    if (m->tag == V_NAT) ctor = is_zero(m) ? G.env.zero : G.env.succ;
    else ctor = head_const(major);
    if (ctor >= G.visible) return NONE;
    while (j < r->rec.nrules && rules[j].ctor != ctor) j++;
    if (j == r->rec.nrules) return NONE;
    const Decl *c = &G.env.decls[ctor];
    u32 nf = rules[j].nf, body = G.pool[f->d + 2 * j], ihs = G.pool[f->d + 2 * j + 1];
    if (c->kind != K_CTOR || c->ctor.nf != nf) return NONE;
    if (m->tag != V_NAT && argc_of(m) != c->ctor.np + nf) return NONE;
    u32 lv = decl_lv(hd);
    u32 *sb = G.fsp, *g = push_args(sb, n->x, f->k), p;
    if (m->tag != V_NAT) { if (nf) g = push_args(g, m->x + c->ctor.np, nf); }
    else if (nf) { if (nf != 1) return NONE; if (!(p = nat_pred(major))) return 0; *--g = p; }
    g -= ihs;
    if (!frame_room(g - 16)) return stop(S_FRAME);
    G.fsp = g;
    u32 v = ev(body, g, lv);
    G.fsp = sb;
    return v && f->k < n->n ? apply(v, FLAT(n->x + f->k), n->n - f->k) : v;
}

static PN u32 (step)(u32 v) {
    const Val GS *n = V(v);
    u32 need;
    if (n->tag == V_PROJ) return field(n->c, n->a, n->b, 0, &need);
    if (n->tag != V_APP) return NONE;
    Val GS *h = V(n->a);
    if (h->tag == V_PROJ) {
        u32 r = field(h->c, h->a, h->b, n->n, &need);
        return r && r != NONE ? apply(r, FLAT(n->x), n->n) : r;
    }
    if (h->tag != V_CONST) return NONE;
    const Decl *d = &G.env.decls[h->a];
    if (d->kind == K_REC) return iota(n, h);
    if (d->kind == K_QUOT) {
        if (d->quot != 2 || n->n < 6) return NONE;
        u32 q = whnf(n->x[5]);
        const Val GS *m = V(q);
        if (m->tag != V_APP || m->n != 3 || V(m->a)->tag != V_CONST || V(m->a)->a != G.env.quot_mk) return NONE;
        u32 r = apply(n->x[3], FLAT(&m->x[2]), 1);
        return r && n->n > 6 ? apply(r, FLAT(n->x + 6), n->n - 6) : r;
    }
    if (d->natop && n->n == 2 && d->kind == K_DEF) return nat_op(d->natop, n->x[0], n->x[1]);
    return NONE;
}

INLINE int inert(Val GS *n) {
    if (n->tag == V_APP) n = V(n->a);
    if (n->tag == V_PROJ) return 0;
    if (n->tag != V_CONST) return 1;
    if (likely(n->flags & F_INERT)) return 1;
    const Decl *d = &G.env.decls[n->a];
    if (d->kind == K_REC || d->kind == K_QUOT || d->natop || n->a == G.env.zero) return 0;
    n->flags |= F_INERT;
    return 1;
}

/* What takes steps is done apart, as most calls end before that and need no frame. */
static PN __attribute__((noinline)) u32 (core_steps)(u32 v0) {
    Val GS *n0 = V(v0);
    if (n0->tag == V_CONST) return mk_nat(0);
    ENTER();
    COUNT(9, 1);
    u32 v = v0;
    for (;;) {
        u32 r = step(v);
        if (r == NONE) break;
        v = r;
        if (V(v)->tag == V_CONST) { if (!(v = whnf_core(v))) return 0; return n0->core = v; }
        if (V(v)->core) { v = V(v)->core; break; }
        if (inert(V(v))) break;
        if (no_step()) return stop(S_STEPS);
    }
    if (V(v)->tag != V_CONST) V(v)->core = v;
    return n0->core = v;
}
static PN __attribute__((noinline)) u32 (core_new)(u32 v0) {
    Val GS *n0 = V(v0);
    if (n0->tag == V_CONST) return n0->a == G.env.zero ? core_steps(v0) : v0; /* core is its list */
    if (inert(n0)) return n0->core = v0;
    return core_steps(v0);
}

/* The definition or theorem at the head unfolded, or NONE. */
static PN u32 (unfold)(u32 v) {
    Val GS *n = V(v);
    /* Of a PI delta is something else, see infer_spine. */
    Val GS *h = head_of(n);
    if (h->tag != V_CONST) return NONE;
    if (n->delta) return n->delta;
    const Decl *d = &G.env.decls[h->a];
    if (d->kind != K_DEF && d->kind != K_THM) return NONE;
    ENTER();
    COUNT(3, 1);
    const Fn *f = fn_of(h->a);
    u32 argc = argc_of(n), r;
    if (f->kind == FN_PROJ && f->k <= argc) {
        /* Straight to the field, if there is one yet. */
        u32 s = n->x[f->i], need, stuck = 0;
        if (!(r = field(s, f->a, f->b, argc - f->k, &need))) return 0;
        if (r == NONE) { r = mk_proj(f->a, f->b, s); stuck = r != ERASED; }
        if (f->k < argc && !(r = apply(r, FLAT(n->x + f->k), argc - f->k))) return 0;
        /* Nothing takes a step in it, or whoever goes on would look for the field once more. */
        if (stuck) V(r)->core = V(r)->wh = r;
        return n->delta = r;
    }
    if (f->kind == FN_CASES && f->k <= argc) {
        if ((r = cases_step(n, h, f)) != NONE) return n->delta = r;
    }
    u32 lv = decl_lv(h);
    u32 body = d->value, i = 0, *sb = G.fsp, *g = sb;
    if (!frame_room(g - 300)) return stop(S_FRAME);
    if (f->k <= argc && f->body) { i = f->k; body = f->body; g = push_args(g, n->x, i); }
    else while (i < argc && E(body)->tag == E_LAM && !(E(E(body)->c)->info & OVER)) { *--g = n->x[i++]; body = E(body)->c; }
    G.fsp = g;
    r = ev_top(body, g, lv);
    G.fsp = sb;
    if (r && i < argc) r = apply(r, FLAT(n->x + i), argc - i);
    return n->delta = r;
}

static PN __attribute__((noinline)) u32 (whnf_new)(u32 v0) {
    Val GS *n0 = V(v0);
    ENTER();
    u32 v = v0;
    for (;;) {
        if (!(v = whnf_core(v))) return 0;
        if (V(v)->wh) { v = V(v)->wh; break; }
        u32 r = unfold(v);
        if (r == NONE) break;
        v = r;
        if (no_step()) return stop(S_STEPS);
    }
    V(v)->wh = v;
    return n0->wh = v;
}

/* ---- Equality. 1 if equal; 0 if not, or not found to be. */
#define EQ_HASH 0x5bd1e995ull /* fits into the instruction */
#define HAVE_MASK (1ull << 63)
#define KIND_AT 60 /* two bits: what an application to at most as many arguments as the type has binders is */
enum { IS_ANY, IS_NO_PROOF, IS_PROOF, NOT_SEEN };
#define FAMILY_AT 56 /* two bits: for compare_new, what may be compared by its arguments */
enum { BY_OTHERS, BY_INDUCTIVE, BY_CTOR, BY_DEFINITION };

/* Whether things of a type in Sort l are proofs. NOT_SEEN if l is too deep. Only a parameter is neither always 0 nor never,
   so it is IS_ANY exactly if no value of the parameters decides for all. */
static u32 sort_kind(u32 l, u32 fuel) {
    for (; fuel; fuel--) {
        const Level *n = &G.env.levels[l];
        if (n->tag == 0) return IS_PROOF;
        if (n->tag == 1) return IS_NO_PROOF;
        if (n->tag == 4) return IS_ANY;
        if (n->tag == 2) {
            u32 k = sort_kind(n->a, fuel - 1);
            if (k == IS_NO_PROOF || k == NOT_SEEN) return k;
            if (k == IS_ANY) { k = sort_kind(n->b, fuel - 1); return k == IS_PROOF ? IS_ANY : k; }
        }
        l = n->b; /* the maximum of 0 and that, or the imax, which is 0 if and only if that is */
    }
    return NOT_SEEN;
}
/* Whether things of type t are proofs, if its text says so: a sort, or an application of a constant or a variable whose own
   type ends in a sort after as many binders. `of` has the types of the n binders around t, and room for MOST_BINDERS. */
#define MOST_BINDERS 256
static u32 kind_of_type(u32 t, u32 *of, u32 n) {
    u32 argc = 0, h, s;
    for (; E(t)->tag == E_PI; t = E(t)->c) { if (n == MOST_BINDERS) return NOT_SEEN; of[n++] = E(t)->b; }
    if (E(t)->tag == E_SORT) return IS_NO_PROOF;
    for (h = t; E(h)->tag == E_APP; h = E(h)->a) argc++;
    int own = E(h)->tag == E_BVAR; /* its universes are those of the declaration, not others put in for them */
    if (own && E(h)->a < n) s = of[n - 1 - E(h)->a];
    else if (E(h)->tag == E_CONST && E(h)->a < G.env.nnames && G.env.by_name[E(h)->a] < G.visible) s = G.env.decls[G.env.by_name[E(h)->a]].type;
    else return NOT_SEEN;
    for (; argc && E(s)->tag == E_PI; s = E(s)->c) argc--;
    if (argc || E(s)->tag != E_SORT || E(s)->a >= G.env.nlevels) return NOT_SEEN;
    u32 k = sort_kind(E(s)->a, 10); /* so not more than 1,024 levels are looked at */
    return k == IS_ANY && !own ? NOT_SEEN : k;
}
/* What make_mask looks for, from the text of the type of d alone. NOT_SEEN if that is not enough, as for one of 20. */
static u32 mask_by_text(u32 d, u64 *mask, u32 *count) {
    u32 of[MOST_BINDERS], n = 0, t = G.env.decls[d].type, k;
    u64 m = 0;
    for (; E(t)->tag == E_PI; t = E(t)->c) {
        if (n == MOST_BINDERS || (k = kind_of_type(E(t)->b, of, n)) == NOT_SEEN) return NOT_SEEN;
        if (k == IS_PROOF && n < 56) m |= 1ull << n;
        of[n++] = E(t)->b;
    }
    if ((k = kind_of_type(t, of, n)) == NOT_SEEN) return k;
    *mask = m | (u64)k << KIND_AT;
    *count = n;
    return k;
}
/* Which of the first arguments of declaration d are proofs, whatever the others and the universes are, and what
   an application of it is. If the text does not say it, the type is looked at for locals and parameters that nothing is
   known of. */
INLINE u64 keep_mask(u32 d, u64 m, u32 n) {
    u32 kind = G.env.decls[d].kind;
    m |= HAVE_MASK | (u64)(kind == K_IND ? BY_INDUCTIVE : kind == K_CTOR ? BY_CTOR : kind == K_DEF ? BY_DEFINITION : BY_OTHERS) << FAMILY_AT;
    __atomic_store_n(&G.pmask[2 * d + 1], n < 255 ? n : 255, __ATOMIC_RELAXED);
    __atomic_store_n(&G.pmask[2 * d], m, __ATOMIC_RELEASE); /* the last, so whoever sees it sees the number too */
    return m;
}
COLD u64 make_mask(u32 d) {
    u64 seen = 0;
    u32 count = 0, by_text = mask_by_text(d, &seen, &count) != NOT_SEEN;
#ifndef HC2_VERIFY /* for tests: the type says the same */
    if (likely(by_text)) return keep_mask(d, seen, count);
#endif
    const Decl *k = &G.env.decls[d];
    volatile u64 m = 0; /* what is known when a stop comes holds */
    volatile u32 n = 0;
    u32 scope = G.scope;
    struct Catch c;
    int64_t steps = G.steps;
    G.steps = 20000;
#ifdef HC2_THREADS
    /* One table for all: what is found holds for every worker. This one says nothing of d to whoever asks in the meantime. */
    for (const struct Masking *p = G.masking; p; p = p->up) if (p->d == d) { G.steps = steps; return HAVE_MASK; }
    struct Masking now = {G.masking, d};
    G.masking = &now;
#else
    G.pmask[2 * d] = HAVE_MASK; /* for whoever asks in the meantime */
    G.pmask[2 * d + 1] = 0;
#endif
    u32 buf[BUF];
    memset(buf, 0, sizeof buf);
    if (k->nparams_u <= MOST_ARGS / 2 && TRY(c)) {
        for (u32 i = 0; i < k->nparams_u; i++) buf[i] = lv_param(0x70000000u + i);
        u32 t = type_of(mk_const(d, buf, k->nparams_u));
        for (;; n++) {
            const Val GS *p = V(t);
            if (p->tag != V_PI) break;
            if (n < 56 && is_prop(p->a)) m |= 1ull << n;
            u32 x = mk_local(p->a);
            G.scope++;
            t = inst(t, x);
        }
        u32 l = sort_of(t);
        if (l == L0) m |= (u64)IS_PROOF << KIND_AT;
        else if (lv_nonzero(l)) m |= (u64)IS_NO_PROOF << KIND_AT;
        G.scope = scope;
        TRIED(c);
        if (by_text && (m != seen || n != count)) abort();
    }
    G.err = 0;
    G.steps = steps - 1;
#ifdef HC2_THREADS
    G.masking = now.up;
#endif
    return keep_mask(d, m, n);
}

/* What the declared type says about v. */
static PN u32 proof_kind(u32 v) {
    const Val GS *n = V(v);
    if (n->tag == V_SORT || n->tag == V_PI || n->tag == V_PIL || n->tag == V_NAT || n->tag == V_STR) return IS_NO_PROOF;
    u32 argc = argc_of(n);
    const Val GS *h = head_of(n);
    if (h->tag != V_CONST) return h->tag >= V_PROOF ? IS_PROOF : IS_ANY;
    u64 m = mask_of(h->a);
    return argc <= __atomic_load_n(&G.pmask[2 * h->a + 1], __ATOMIC_RELAXED) ? m >> KIND_AT & 3 : IS_ANY;
}

/* An entry of the table of pairs is the pair, the smaller first, and in the lowest bit of the word, which no id has,
   whether they are equal. */
INLINE u64 pair_key(u32 a, u32 b) { u64 x = (u64)a << 32 | b, y = x << 32 | x >> 32; return x < y ? x : y; }
INLINE u64 pair_at(u64 key) {
    u64 at = key * EQ_HASH >> 40 & G.eqs_mask;
    __asm__("" : "+r"(at)); /* or Clang knows that it is small, and makes the address by two instructions more */
    return at;
}
#define PAIR(at) (*((u64 GS *)OFF(EQS_AT) + (at)))
static PN int compare_new(u32 a, u32 b, int types, u64 key, u64 at);
INLINE int compare_at(u32 a, u32 b, int types) {
    u64 key = pair_key(a, b), at = pair_at(key), r = PAIR(at) ^ key;
    if (r <= 1) return r;
    return compare_new(a, b, types, key, at);
}
static PN int eq_args(const Val GS *x, const Val GS *y) {
    if (x->n != y->n) return 0;
    const Val GS *h = V(x->a);
    u64 skip = h->tag == V_CONST ? PROOFS(mask_of(h->a)) : 0;
    for (u32 i = 0, n = x->n; i < n; i += 8, skip >>= 8) {
        u32 m = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(gload8(x->x + i), gload8(y->x + i)))) & 0xff & ~(u32)skip;
        if (n - i < 8) m = _bzhi_u32(m, n - i); /* not without the question: the instruction takes 8 bits of a number that can be MOST_LONG */
        for (; m; m &= m - 1) { u32 j = i + __builtin_ctz(m); if (!compare_at(x->x[j], y->x[j], 0)) return 0; }
    }
    return 1;
}
/* The same constant with equal universes: that is one value. Then its arguments. */
static PN int same_head(u32 a, u32 b) {
    const Val GS *x = V(a), *y = V(b);
    return x->tag == V_APP && y->tag == V_APP && x->a == y->a && eq_args(x, y);
}
#define FAILED_MASK 0xffffu
/* same_head for a few steps. Within such a try the others share its limit. */
static PN int try_same_head(u32 a, u32 b, int64_t budget) {
    if (V(a)->tag != V_APP || V(b)->tag != V_APP || V(a)->a != V(b)->a) return 0;
    u64 key = (u64)a << 32 | b, *known = &G.failed[key * 0x9e3779b97f4a7c15ull >> 48];
    if (*known == key) return 0;
    int r;
    if (G.trying || budget > G.steps) r = same_head(a, b);
    else {
        int64_t left = G.steps;
        struct Catch c;
        if (TRY(c)) {
            G.trying = 1;
            G.steps = budget;
            r = same_head(a, b);
            TRIED(c);
            G.trying = 0;
        } else {
            if (G.err != S_STEPS && G.err != S_WIDE) stop(G.err);
            G.err = 0;
            r = 0;
        }
        G.steps = left - (budget - (G.steps < 0 ? 0 : G.steps));
    }
    if (!r) *known = key;
    return r;
}

/* A second frame while the first, at G.fsp or above it, may still get WALK values before it. */
#define WALK 48
static PN int eq_binder(u32 a, u32 b) {
    u32 scope = G.scope, *sb = G.fsp;
    int r = 0;
    for (;;) {
        const Val GS *x = V(a), *y = V(b);
        if (x->a != y->a && !compare(x->a, y->a, 1)) break;
        u32 l = 0, tag = x->tag == V_PIL || y->tag == V_PIL ? E_BVAR : E(x->b)->tag;
        if (uses(x) || uses(y)) { if (!(l = mk_local(x->a))) break; G.scope++; }
        if (x->tag == y->tag && (tag == E_PI || tag == E_LAM) && E(y->b)->tag == tag && !((E(x->b)->info | E(y->b)->info) & OVER)
            && x->tag == (tag == E_PI ? V_PI : V_LAM)) {
            /* The types or lambdas between are not made. */
            u32 e = x->b, f = y->b, lx = x->c, ly = y->c, n = 1;
            u32 *g = new_frame(x->x, E(e)->info >> 1);
            *--g = l;
            G.fsp = g - WALK;
            u32 *h = new_frame(y->x, E(f)->info >> 1);
            *--h = l;
            if (!frame_room(h - WALK)) { stop(S_FRAME); break; }
            int same = 1;
            for (; n < WALK && E(e)->tag == tag && E(f)->tag == tag && !((E(E(e)->c)->info | E(E(f)->c)->info) & OVER); n++) {
                G.fsp = h;
                u32 p = ev(E(e)->b, g, lx), q = p ? ev(E(f)->b, h, ly) : 0;
                if (!q || (p != q && !compare(p, q, 1))) { same = 0; break; }
                e = E(e)->c;
                f = E(f)->c;
                l = 0;
                if ((E(e)->info | E(f)->info) & 1) { if (!(l = mk_local(p))) { same = 0; break; } G.scope++; }
                *--g = l;
                *--h = l;
            }
            G.fsp = h;
            if (same) a = ev(e, g, lx), b = a ? ev(f, h, ly) : 0;
            G.fsp = sb;
            if (!same || !b) break;
        } else if (!(a = open_with(a, l)) || !(b = open_with(b, l))) break;
        if (a == b) { r = 1; break; }
        u32 s = V(a)->tag, t = V(b)->tag;
        if (!((IS_PI(s) && IS_PI(t)) || (s == V_LAM && t == V_LAM))) { r = compare(a, b, 0); break; }
        if (no_step()) { stop(S_STEPS); break; }
    }
    G.scope = scope;
    G.fsp = sb;
    return r;
}

/* 0 undecided, 1 equal, 2 not */
static PN u32 eq_quick(u32 a, u32 b) {
    u32 s = V(a)->tag, t = V(b)->tag;
    if ((IS_PI(s) && IS_PI(t)) || (s == V_LAM && t == V_LAM)) return eq_binder(a, b) ? 1 : 2;
    if (s == t && (s == V_SORT || s == V_NAT || s == V_STR)) return 2;
    return 0;
}

static PN u32 eq_struct(u32 k, u32 o) {
    u32 cd = head_const(k);
    if (cd == NONE || G.env.decls[cd].kind != K_CTOR || head_const(o) == cd) return 0;
    const Decl *c = &G.env.decls[cd];
    const Val GS *n = V(k);
    u32 argc = argc_of(n);
    if (argc != c->ctor.np + c->ctor.nf || c->ctor.ind >= G.visible) return 0;
    const Decl *ind = &G.env.decls[c->ctor.ind];
    if (ind->kind != K_IND || !(ind->flags & D_ETA)) return 0;
    u32 kt = type_of(k), ot = kt ? type_of(o) : 0;
    if (!ot || !compare(kt, ot, 1)) return 2;
    if (is_prop(kt)) return 0;
    for (u32 i = 0; i < c->ctor.nf; i++) {
        u32 f = mk(V_PROJ, c->ctor.ind, i, o);
        if (!f || !compare(n->x[c->ctor.np + i], f, 0)) return 2;
    }
    return 1;
}

/* A structure without fields has one value. */
static PN int eq_unit(u32 a, u32 b) {
    u32 t = type_of(a);
    if (!t || !(t = whnf(t))) return 0;
    u32 d = head_const(t);
    if (d == NONE || G.env.decls[d].kind != K_IND) return 0;
    const Decl *ind = &G.env.decls[d];
    if (!(ind->flags & D_ETA) || argc_of(V(t)) != ind->ind.np || ind->ind.ctor >= G.visible) return 0;
    const Decl *c = &G.env.decls[ind->ind.ctor];
    if (c->kind != K_CTOR || c->ctor.nf) return 0;
    u32 o = type_of(b);
    return o && compare(t, o, 1);
}

static PN int eq_whnf(u32 a, u32 b) {
    const Val GS *x = V(a), *y = V(b);
    if (unlikely((x->tag == V_STR || y->tag == V_STR) && !G.env.modern)) {
        u32 o = open_text(x->tag == V_STR ? a : b);
        return o && compare(o, x->tag == V_STR ? b : a, 0);
    }
    if (x->tag == V_NAT || y->tag == V_NAT) {
        u32 num = a;
        if (x->tag != V_NAT) { const Val GS *t = x; x = y; y = t; num = b; }
        if (y->tag != V_APP || y->n != 1 || V(y->a)->tag != V_CONST || V(y->a)->a != G.env.succ || is_zero(x)) return 0;
        u32 p = nat_pred(num);
        return p && compare(p, y->x[0], 0);
    }
    if (x->tag == y->tag) {
        if (x->tag == V_APP) {
            if (same_head(a, b)) return 1;
            if (x->n == y->n && x->a != y->a && V(x->a)->tag != V_CONST && V(y->a)->tag != V_CONST)
                if (compare(x->a, y->a, 0) && eq_args(x, y)) return 1;
        } else if (x->tag == V_PROJ && x->a == y->a && x->b == y->b && compare(x->c, y->c, 0)) return 1;
    }
    if (x->tag == V_LAM || y->tag == V_LAM) {
        u32 lam = x->tag == V_LAM ? a : b, o = x->tag == V_LAM ? b : a;
        u32 t = type_of(o);
        if (!t || !(t = whnf(t)) || !IS_PI(V(t)->tag) || !compare(V(lam)->a, V(t)->a, 1)) return 0;
        u32 l = mk_local(V(lam)->a);
        if (!l) return 0;
        G.scope++;
        u32 x1[8] = {l}, p = inst(lam, l), q = p ? apply(o, x1, 1) : 0;
        int r = q && compare(p, q, 0);
        G.scope--;
        return r;
    }
    u32 r = eq_struct(a, b);
    if (!r) r = eq_struct(b, a);
    if (r) return r == 1;
    return eq_unit(a, b);
}

INLINE u32 rank(u32 v) {
    const Val GS *n = V(v);
    if (likely(n->tag == V_APP)) n = V(n->a);
    return likely(n->tag == V_CONST) ? G.env.decls[n->a].rank : 0;
}

/* Whether v is a proof without a type: ERASED, or a lambda that gives that. */
static PN int untyped_proof(u32 v) {
    u32 scope = G.scope;
    for (; V(v)->tag == V_LAM; G.scope++) {
        if (no_step()) return stop(S_STEPS);
        v = inst(v, mk_local(V(v)->a));
    }
    G.scope = scope;
    return v == ERASED;
}

/* Whether two are one value or, for a few steps, the same constant with equal arguments. Most that are asked about have
   other heads, which one look tells. */
INLINE int alike(u32 v, u32 w) {
    if (v == w) return 1;
    u64 first = *(const u64_u GS *)V(v);
    return !((first ^ *(const u64_u GS *)V(w)) & ~0xff00ull) && (u8)first == V_APP && try_same_head(v, w, 4096); /* all but the flags */
}
/* The last values that one side of a comparison was before its head was unfolded. Each is equal by definition to what the
   side is now, so the other side is equal to that if it is equal to any of them. It often gets to one of them later: ranks
   go by the height of definitions, and the two may go through the same one by different ways. Not to have all of them
   only means that both sides go on. */
#define FORMS 8
typedef struct { u32 v[FORMS], n; } Forms;
INLINE void went(Forms *f, u32 v) { f->v[f->n++ % FORMS] = v; }
static PN __attribute__((noinline)) int met(u32 v, const Forms *f) {
    for (u32 i = f->n < FORMS ? f->n : FORMS; i-- > 0;) if (alike(v, f->v[i])) return 1;
    return 0;
}
/* whnf of v0, which whnf_core has nothing to do for, or NONE if it becomes one of `f` on the way. */
static PN __attribute__((noinline)) u32 whnf_past(u32 v0, const Forms *f) {
    u32 v = v0;
    for (u32 u; (u = unfold(v)) != NONE;) {
        v = whnf_core(u);
        if (met(v, f)) return NONE;
        if (no_step()) return stop(S_STEPS);
    }
    V(v)->wh = v;
    return V(v0)->wh = v;
}

/* `tried`: that they have the same head and other arguments is known. */
static PN __attribute__((noinline)) int eq_new(u32 a, u32 b, int types, int tried) {
    u32 q = 0;
    const Val GS *x = V(a), *y = V(b);
    if (!tried && x->tag == V_APP && y->tag == V_APP) {
        const Val GS *hx = V(x->a), *hy;
        if (hx->tag == V_CONST && (x->a == y->a || ((hy = V(y->a))->tag == V_CONST && hx->a == hy->a))) {
            const Decl *k = &G.env.decls[hx->a];
            if (k->kind == K_IND) return x->a == y->a && eq_args(x, y);
            if (k->kind == K_CTOR && x->n == y->n && x->a == y->a && (types || proof_kind(a) == IS_NO_PROOF)) {
                if (eq_args(x, y)) return 1;
            }
            if (k->kind == K_DEF) {
                tried = 1;
                if (x->a == y->a && try_same_head(a, b, k->flags & D_REGULAR ? 20000 : 4096)) return 1;
            }
        }
    } else if (!tried && (q = eq_quick(a, b))) return q == 1;
    if (!types && x->tag != V_SORT && !IS_PI(x->tag)) {
        u32 p = proof_kind(a), r;
        if (p != IS_NO_PROOF && (r = proof_kind(b)) != IS_NO_PROOF) {
            /* Two things that are compared have one type, but for types, so what is compared to a proof is one of the same. */
            int left = untyped_proof(a), right = untyped_proof(b);
            if (left && right) return 1;
            if (left) return r == IS_PROOF || is_prop(type_of(b));
            if (right) return p == IS_PROOF || is_prop(type_of(a));
            u32 ta = type_of(a);
            if (p == IS_PROOF || r == IS_PROOF || is_prop(ta)) { u32 tb = type_of(b); return tb && compare(ta, tb, 1); }
        }
    }
    u32 a0 = a, b0 = b;
    if (!(a = whnf_core(a)) || !(b = whnf_core(b))) return 0;
    if (a == b) return 1;
    if ((a != a0 || b != b0) && (q = eq_quick(a, b))) return q == 1;
    if (a != a0 || b != b0) tried = 0;
    Forms fa, fb;
    fa.n = fb.n = 0;
    for (u32 ra = rank(a), rb = rank(b); ra | rb; tried = 0) {
        if (ra == rb && !tried && try_same_head(a, b, 4096)) return 1;
        if (!ra || !rb) {
            /* If the end is known already there is no way to look at. */
            if (ra && !(a = fb.n && !V(a)->wh ? whnf_past(a, &fb) : whnf(a))) return 0;
            if (rb && !(b = fa.n && !V(b)->wh ? whnf_past(b, &fa) : whnf(b))) return 0;
            if (a == b || a == NONE || b == NONE) return 1;
            if ((q = eq_quick(a, b))) return q == 1;
            break;
        }
        int left = ra >= rb, right = rb >= ra;
        u32 was = a;
        if (left) {
            went(&fa, a);
            u32 u = unfold(a);
            if (!u || u == NONE || !(a = whnf_core(u))) return 0;
            ra = rank(a);
            if (right && alike(a, b)) return 1; /* one of two in a chain, such as from a class to what it extends */
        }
        if (right) {
            went(&fb, b);
            u32 u = unfold(b);
            if (!u || u == NONE || !(b = whnf_core(u))) return 0;
            rb = rank(b);
            if (left && alike(was, b)) return 1;
        }
        if (a == b) return 1;
        if ((q = eq_quick(a, b))) return q == 1;
        if (no_step()) return stop(S_STEPS);
    }
    return eq_whnf(a, b);
}

/* What the table does not know. Two of three are applications of one constant to other arguments, and most of these are
   equal as their arguments are: this is found here, with a small frame. The rest is done apart. */
static PN __attribute__((noinline)) int compare_new(u32 a, u32 b, int types, u64 key, u64 at) {
    const Val GS *x = V(a), *y = V(b);
    u64 first = *(const u64_u GS *)x;
    int r, tried = 0;
    ENTER();
    COUNT(4, 1);
    if (likely(!((first ^ *(const u64_u GS *)y) & ~0xff00ull)) && likely((u8)first == V_APP)) { /* all but the flags */
        const Val GS *h = V(first >> 32);
        u32 n = first >> 16 & 0xffff;
        if (h->tag != V_CONST || unlikely(n > 8)) goto other;
        const u64 *of = &G.pmask[2 * (u64)h->a];
        u64 m = __atomic_load_n(of, __ATOMIC_ACQUIRE);
        u32 family = m >> FAMILY_AT & 3;
        if (unlikely(!family)) goto other;
        if (family == BY_CTOR && !types && ((m >> KIND_AT & 3) != IS_NO_PROOF || n > __atomic_load_n(of + 1, __ATOMIC_RELAXED))) goto other;
#if WIDE
        u32 left = _mm256_cmpneq_epi32_mask(gload8(x->x), gload8(y->x));
#else
        u32 left = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(gload8(x->x), gload8(y->x))));
#endif
        for (left = _bzhi_u32(left & ~(u32)m, n); left; left &= left - 1) {
            u32 i = __builtin_ctz(left), p = x->x[i], q = y->x[i];
            u64 key2 = pair_key(p, q), at2 = pair_at(key2), known = PAIR(at2) ^ key2;
            if (known == 1) continue;
            if (known) {
                if (family == BY_DEFINITION && !G.trying) {
                    if (try_same_head(a, b, G.env.decls[h->a].flags & D_REGULAR ? 20000 : 4096)) break;
                } else if (compare_new(p, q, 0, key2, at2)) continue;
            }
            if (family == BY_INDUCTIVE) { PAIR(at) = key; return 0; }
            tried = family == BY_DEFINITION;
            goto other;
        }
        PAIR(at) = key | 1;
        return 1;
    }
other:
    r = eq_new(a, b, types, tried);
    PAIR(at) = key | r;
    return r;
}
static PN __attribute__((noinline)) int compare(u32 a, u32 b, int types) { return a == b || compare_at(a, b, types); }

/* ---- Checking terms */
static PN u32 (infer)(u32 e, const u32 *fr, u32 lv);
static PN u32 (infer_app)(u32 e, const u32 *fr, u32 lv);
static PN u64 infer_both(u32 e, const u32 *fr, u32 lv);
/* Numbers of values are even, so a type that is kept can have this: a lambda or let was checked against it. It holds
   for the values in the key, but it may name locals that these do not have, which may be gone when the term is met
   again. So it only answers whether the term has that very type. All other types that are kept were made from the key. */
#define CHECKED 1u
NOINLINE u32 (infer_other)(u32 e, const u32 *fr, u32 lv) {
    const Expr *n = E(e);
    /* A term that occurs once is not asked about again. */
    if (!(__atomic_load_n(&n->shared, __ATOMIC_RELAXED) & 1) && (n->tag == E_LET || n->d == e)) return infer_new(e, fr, lv);
    Slot s;
    u32 val, ty;
    look(&s, n, n->tag == E_LET ? &e : &n->d, fr, lv, &val, &ty);
    if (ty && likely(!(ty & CHECKED))) return ty;
    u32 t = infer_new(e, fr, lv);
    if (t) keep_with(&s, val, t);
    return t;
}
INLINE u32 (infer_at)(u32 e, const u32 *fr, u32 lv) {
    const Expr *n = E(e);
    u32 tag = n->tag;
    if (BARE >> tag & 1) { u32 v = atom(e, lv); return likely(v) ? type_of(v) : 0; }
    if (tag == E_BVAR) { u32 v = var(n, fr); return likely(v) ? type_of(v) : stop(S_WIDE); }
    if (tag != E_APP) return infer_other(e, fr, lv);
    if (!(__atomic_load_n(&n->shared, __ATOMIC_RELAXED) & 1) && n->d == e) return infer_app(e, fr, lv); /* it occurs once and is not asked about again */
    Slot s;
    u32 val, t = look_ty(&s, n, &n->d, fr, lv, &val);
    if (likely(t)) return t;
    if (unlikely(val)) { /* apart, or it would be kept for the others too */
        if ((t = infer_app(e, fr, lv))) keep_ty(&s, val, t);
        return t;
    }
    if ((t = infer_app(e, fr, lv))) keep_ty(&s, 0, t);
    return t;
}
static PN u32 (infer)(u32 e, const u32 *fr, u32 lv) { return infer_at(e, fr, lv); }
/* That e has the type t, itself known to be one. */
static PN int check(u32 e, const u32 *fr, u32 lv, u32 t);

/* That e is a type. Its universe, and its value too. */
static PN u32 (type_value)(u32 e, const u32 *fr, u32 lv, u32 *val) {
    const Expr *n = E(e);
    if (n->tag == E_APP) {
        Slot s;
        u32 v0, t0, l;
        if (!find(&s, n, &n->d, fr, lv, 1)) {
            u64 got = infer_both(e, fr, lv);
            t0 = (u32)got; v0 = got >> 32;
            if (!(l = as_sort(t0))) return 0;
            keep(&s, v0, t0);
            *val = v0;
            return l;
        }
        v0 = s.val; t0 = s.ty;
        u32 t = t0, v = v0;
        if (!t && !(t = infer_app(e, fr, lv))) return 0;
        if (!(l = as_sort(t))) return 0;
        if (!v && !(v = own_value(&s)) && !(v = ev_app(e, fr, lv))) return 0;
        if (t != t0 || v != v0) keep(&s, v, t);
        *val = v;
        return l;
    }
    /* A variable or an atom has its type with its value, so it is looked up once. */
    u32 v = n->tag == E_BVAR ? read_var(fr, n->a) : BARE >> n->tag & 1 ? atom(e, lv) : 0;
    if (likely(v)) { *val = v; return as_sort(type_of(v)); }
    u32 t = infer(e, fr, lv);
    if (!t || !(t = as_sort(t))) return 0;
    return (*val = ev(e, fr, lv)) ? t : 0;
}

/* The value of the argument e if it has type `dom`, 1 if it has and is not needed. 1 is no id. */
INLINE u32 (check_kept)(const Expr *n, u32 e, const u32 *fr, u32 lv, u32 dom, u32 need, int app) {
    Slot s;
    u32 val, ty;
#ifdef HC2_ASSERT
    if (!dom) abort(); /* or a value whose type is not known would do */
#endif
    int was = find(&s, n, &n->d, fr, lv, 1);
    if (likely(was)) {
        val = s.val; ty = s.ty;
        if (likely(ty == dom)) { /* dom is no 0: it is of a V_PI or V_PIL, made after a check of it */
            if (!(need & 1)) return 1;
            if (likely(val)) return val;
        }
    } else {
        u32 t, v = 0;
        if (app && (need & 1)) { u64 both = infer_both(e, fr, lv); t = (u32)both; v = both >> 32; }
        else if (!(t = app ? infer_app(e, fr, lv) : infer_new(e, fr, lv))) return 0;
        if (t != dom && !compare(t, dom, 1)) return stop(S_MISMATCH);
        if (!(need & 1)) { keep_with(&s, 0, t); return 1; }
        if (!app && !(v = ev_miss(e, fr, lv))) return 0;
        keep(&s, v, t);
        return v;
    }
    u32 t = ty, v = val;
    if (!t) {
        if (!(t = app ? infer_app(e, fr, lv) : infer_new(e, fr, lv))) return 0;
    }
    if (t != dom && !compare(t, dom, 1)) return stop(S_MISMATCH);
    if ((need & 1) && !v && !(v = own_value(&s)) && !(v = app ? ev_app(e, fr, lv) : ev_miss(e, fr, lv))) return 0;
    if (t != ty || v != val) keep(&s, v, t);
    return need & 1 ? v : 1;
}
NOINLINE u32 (check_other)(u32 e, const u32 *fr, u32 lv, u32 dom, u32 need) {
    const Expr *n = E(e);
    if (n->tag == E_PI || n->tag == E_PROJ) return check_kept(n, e, fr, lv, dom, need, 0);
    if (!check(e, fr, lv, dom)) return 0;
    return need & 1 ? ev(e, fr, lv) : 1;
}
INLINE u32 (check_arg)(u32 e, const u32 *fr, u32 lv, u32 dom, u32 need) {
    const Expr *n = E(e);
    u32 v, t;
    COUNT(6, 1);
    if (n->tag == E_APP) {
        /* It occurs once, and its value is not needed here: nobody asks for its type again. */
        if (!(need & 1) && app_once(e) && n->d == e) {
            t = infer_app(e, fr, lv);
            return likely(t == dom) || compare(t, dom, 1) ? 1 : stop(S_MISMATCH);
        }
        return need & 1 ? check_kept(n, e, fr, lv, dom, 1, 1) : check_kept(n, e, fr, lv, dom, 0, 1);
    }
    u32 tag = AGAIN(n->tag);
    if (tag == E_BVAR) { if (unlikely(!(v = var(n, fr)))) return stop(S_WIDE); }
    else if (BARE >> tag & 1) { if (unlikely(!(v = atom(e, lv)))) return 0; }
    else return check_other(e, fr, lv, dom, need);
    if (unlikely(!(t = type_of(v)))) return 0;
    return likely(t == dom) || compare(t, dom, 1) ? v : stop(S_MISMATCH);
}

/* The type of the head of an application, and its value: 0 if that is a lambda, which may read less than all arguments, or if
   the head is another term than here, of which then nothing was asked: what is in no table must not be inferred twice. */
INLINE u32 infer_head(u32 e, const u32 *fr, u32 lv, u32 *f) {
    const Expr *n = E(e);
    u32 tag = n->tag, v;
    if (tag == E_APP) {
        Slot s;
        u32 val, ty;
        look(&s, n, &n->d, fr, lv, &val, &ty);
        if (unlikely(!ty)) {
            ty = infer_app(e, fr, lv);
            if (!val) val = ev_top(e, fr, lv);
            keep(&s, val, ty);
        } else if (!val) {
            if (!(val = own_value(&s))) val = ev_top(e, fr, lv);
            keep(&s, val, ty);
        }
        *f = V(val)->tag == V_LAM ? 0 : val;
        return ty;
    }
    if (BARE >> tag & 1) v = atom(e, lv);
    else if (tag == E_BVAR) v = read_var(fr, n->a);
    else return 0;
    *f = V(v)->tag == V_LAM ? 0 : v;
    return type_of(v);
}
/* The value of the application e: f to the n values at the end of `args`, which has room for 16 words after them. */
INLINE u32 spine_value(u32 e, const u32 *fr, u32 lv, u32 f, u32 *args, u64 from, u64 proofs) {
    const Val GS *h = V(f);
    u32 n = 32 - from;
    if (h->tag == V_APP) return join(f, args + from, n);
    if (unlikely(h->tag == V_CONST && h->a == G.env.succ)) return ev_app(e, fr, lv);
    store8(args + 32, _mm256_setzero_si256());
#if WIDE
    store8(args + 40, _mm256_setzero_si256());
#endif
    return likely(h->flags & F_USUAL) ? mk_app(f, args + from, n) : made_of(f, args + from, n, proofs);
}
/* The type of an application, in the upper half of the result its value if `both` and if that is known, or 0: then every argument
   is evaluated for its check, and nothing of them is looked up once more to make the value. */
INLINE u64 infer_spine(u32 e, const u32 *fr, u32 lv, int both) {
    u32 args[32 + 16], f = 0;
    u64 h = e, n = 32;
    ENTER_PART();
    COUNT(5, 1);
    /* As in ev_direct, up to where that is of use. */
#define ONE_MORE(k) args[32 - (k)] = app_arg(h); h = app_fn(h); if (!app_once(h)) { n = 32 - (k); goto all; }
    ONE_MORE(1) ONE_MORE(2) ONE_MORE(3) ONE_MORE(4) ONE_MORE(5) ONE_MORE(6) ONE_MORE(7) ONE_MORE(8)
#undef ONE_MORE
    n = 24;
    do { args[n - 1] = app_arg(h); h = app_fn(h); } while (--n && app_once(h));
all:;
    u64 i = n; /* the arguments that are left are from this place on */
    if (i == 32) __builtin_unreachable(); /* there is one at least */
    u32 t = both ? infer_head((u32)h, fr, lv, &f) : infer_at((u32)h, fr, lv);
    if (both && unlikely(!f)) return infer_app(e, fr, lv);
    /* The arguments that are proofs, by their places in `args`. They are checked like all others, and not evaluated. */
    u64 proofs = both && !(V(f)->flags & F_USUAL) ? proofs_of(f) << n : 0;
    for (;;) {
        if (unlikely(!t)) return 0;
        if (i == 32) return both ? (u64)spine_value(e, fr, lv, f, args, n, proofs) << 32 | t : t;
        const Val GS *p = V(t);
        if (unlikely(p->tag != V_PI)) {
            if (AGAIN(p->tag) != V_PIL) {
                if (!(t = whnf_apart(t))) return 0;
                p = V(t);
                if (!IS_PI(p->tag)) return stop(S_TYPE);
            }
            if (p->tag == V_PIL) {
                u32 x = args[i] = check_arg(args[i], fr, lv, p->a, 1);
                i++;
                t = x ? open_with(t, x) : 0;
                continue;
            }
        }
        u32 body = p->b, plv = p->c, dom = p->a;
        u64 mb = E(body)->info;
        u32 *g;
        if (!(mb & 1)) {
            /* The type of the rest is the same for all arguments, so it stays with the type. */
            int erased = both && proofs >> i & 1;
            u32 x = check_arg(args[i], fr, lv, dom, both && !erased);
            if (both) args[i] = erased ? ERASED : x;
            i++;
            u32 rest = KNOWN(p->delta);
            if (rest) { t = rest; continue; }
            u32 *sb = G.fsp;
            g = open_frame(p, body, mb) - 1;
            if (!frame_fits(g, mb)) return stop(S_FRAME);
            G.fsp = g;
            *g = 0;
            t = ev(body, g, plv);
            G.fsp = sb;
            NOTE(((Val GS *)p)->delta, t);
            continue;
        }
        u32 *sb = G.fsp;
        g = open_frame(p, body, mb);
        if (!frame_fits(g, mb)) return stop(S_FRAME);
        G.fsp = g - 32; /* for all that come before it now */
        for (;;) {
            u32 need = mb;
            int erased = both && proofs >> i & 1;
            if (both) need = !erased;
            else __asm__("" : "+r"(need)); /* only the lowest bit counts, and it is tested where it is asked for */
            u32 x = check_arg(args[i], fr, lv, dom, need);
            if (erased) x = ERASED;
            if (both) args[i] = x;
            i++;
#ifdef HC2_ASSERT
            *--g = mb & 1 ? x : 0; /* any read of it traps: see all_there, var and spine_words */
#else
            *--g = x; /* 1, or a value, if it is not needed: then nothing reads it */
#endif
            const Expr *b = E(body);
            if (i == 32 || b->tag != E_PI) break;
            mb = E(b->c)->info;
            if (unlikely(mb & OVER)) break;
            if (!(dom = ev(b->b, g, plv))) { G.fsp = sb; return 0; }
            body = b->c;
        }
        t = ev(body, g, plv);
        G.fsp = sb;
    }
}

static PN u32 (infer_app)(u32 e, const u32 *fr, u32 lv) { return infer_spine(e, fr, lv, 0); }
/* The value is in the upper half. */
static PN u64 infer_both(u32 e, const u32 *fr, u32 lv) {
    u64 r = infer_spine(e, fr, lv, 1);
    return likely(r >> 32) ? r : r | (u64)ev_app(e, fr, lv) << 32;
}

static PN const u32 *check_let(const Expr *n, const u32 *fr, u32 lv) {
    u32 ty, x = 0, l = type_value(n->b, fr, lv, &ty);
    if (!check(n->c, fr, lv, ty)) return 0;
    u64 m = E(n->d)->info;
    if (m & 1) x = l == L0 ? mk_proof(ty) : ev(n->c, fr, lv);
    fr = push(fr, x, m, n->d);
    if (!frame_room(fr)) { stop(S_FRAME); return 0; }
    return fr;
}

static PN u32 (infer_new)(u32 e, const u32 *fr, u32 lv) {
    const Expr *n = E(e);
    ENTER();
    u32 *sb = G.fsp, scope = G.scope, t = 0;
    if (n->tag == E_LAM || n->tag == E_PI) {
        u32 dom, l1 = type_value(n->b, fr, lv, &dom), x = 0;
        u64 m = E(n->c)->info;
        if (m & 1) { if (!(x = mk_local(dom))) return 0; G.scope++; }
        const u32 *g = push(fr, x, m, n->c);
        t = frame_fits(g, m) ? infer(n->c, g, lv) : stop(S_FRAME);
        if (t && n->tag == E_PI) {
            u32 l2 = as_sort(t), l = l2 ? lv_imax(l1, l2) : 0;
            t = l ? mk(V_SORT, l, 0, 0) : 0;
        }
        G.fsp = sb;
        G.scope = scope;
        /* The body is well typed for a local, so it is for every value of the domain. */
        if (t && n->tag == E_LAM) { u32 v = ev(e, fr, lv); t = v ? type_of(v) : 0; }
    } else if (n->tag == E_LET) {
        const u32 *g = check_let(n, fr, lv);
        t = g ? infer(n->d, g, lv) : 0;
        G.fsp = sb;
    } else if (n->tag == E_PROJ) {
        u32 st = infer(n->c, fr, lv), v = st ? ev(n->c, fr, lv) : 0;
        u32 d = n->a < G.env.nnames ? G.env.by_name[n->a] : NONE;
        t = v ? proj_type(d, n->b, v, st) : 0;
    } else return stop(S_KIND);
    return t;
}

/* Lambdas and lets against a type, whose binders are entered together with them. */
static PN int check_binder(u32 e, const u32 *fr, u32 lv, u32 t) {
    ENTER();
    u32 *sb = G.fsp, scope = G.scope;
    int r = 0;
    for (;;) {
        const Expr *n = E(e);
        if (n->tag == E_LAM) {
            const Val GS *p = V(t);
            if (!IS_PI(p->tag)) {
                if (!(t = whnf_apart(t))) break;
                p = V(t);
                if (!IS_PI(p->tag)) { stop(S_TYPE); break; }
            }
            u32 dom, x = 0;
            u64 m = E(n->c)->info;
            if (!type_value(n->b, fr, lv, &dom)) break;
            if (dom != p->a && !compare(dom, p->a, 1)) { stop(S_MISMATCH); break; }
            if ((m & 1) || uses(p)) { if (!(x = mk_local(dom))) break; G.scope++; }
            fr = push(fr, x, m, n->c);
            if (!frame_room(fr)) { stop(S_FRAME); break; }
            e = n->c;
            u32 tb = p->b, plv = p->c;
            if (p->tag == V_PI && E(tb)->tag == E_PI && E(e)->tag == E_LAM && !(E(tb)->info & OVER)) {
                /* The types between are not made. */
                u32 *f = (u32 *)fr;
                G.fsp = f - WALK;
                u32 *g = new_frame(p->x, E(tb)->info >> 1);
                *--g = x;
                if (!frame_room(g - WALK)) { stop(S_FRAME); break; }
                for (u32 k = 0; k < WALK && E(e)->tag == E_LAM && E(tb)->tag == E_PI && !((E(E(e)->c)->info | E(E(tb)->c)->info) & OVER); k++) {
                    G.fsp = g;
                    type_value(E(e)->b, f, lv, &dom);
                    u32 want = ev(E(tb)->b, g, plv);
                    if (dom != want && !compare(dom, want, 1)) stop(S_MISMATCH);
                    e = E(e)->c;
                    tb = E(tb)->c;
                    x = 0;
                    if ((E(e)->info | E(tb)->info) & 1) { x = mk_local(dom); G.scope++; }
                    *--f = x;
                    *--g = x;
                }
                G.fsp = g;
                if (!(t = ev(tb, g, plv))) break;
                G.fsp = f;
                fr = f;
            } else if (!(t = open_with(t, x))) break;
        } else if (n->tag == E_LET) {
            if (!(fr = check_let(n, fr, lv))) break;
            e = n->d;
        } else if (app_once(e) && n->d == e) { /* the most frequent, as `check` would do it */
            u32 k = infer_app(e, fr, lv);
            if (k) r = k == t || compare(k, t, 1) ? 1 : (stop(S_MISMATCH), 0);
            break;
        } else { r = check(e, fr, lv, t); break; }
        if (no_step()) { stop(S_STEPS); break; }
    }
    G.fsp = sb;
    G.scope = scope;
    return r;
}

static PN int check(u32 e, const u32 *fr, u32 lv, u32 t) {
    const Expr *n = E(e);
    if (n->tag == E_LAM || n->tag == E_LET) {
        if (!(__atomic_load_n(&n->shared, __ATOMIC_RELAXED) & 1) && (n->tag == E_LET || n->d == e)) return check_binder(e, fr, lv, t);
        Slot s;
        u32 val, ty;
        look(&s, n, n->tag == E_LET ? &e : &n->d, fr, lv, &val, &ty);
        if ((ty | CHECKED) == (t | CHECKED)) return 1;
        if (!check_binder(e, fr, lv, t)) return 0;
        keep_with(&s, val, t | CHECKED);
        return 1;
    }
    u32 k = infer(e, fr, lv);
    return k == t || compare(k, t, 1) ? 1 : (stop(S_MISMATCH), 0);
}

/* ---- Declarations */
/* The universes of a declaration for itself. Most have the same names as the one before. */
static u32 own_universes(const u32 *names, u32 n) {
    u32 same = n == G.own_n;
    for (u32 i = 0; i < n && same; i++) same = names[i] == G.own_names[i];
    if (same) return G.own_lv;
    u32 buf[BUF], lv;
    if (2 * n > MOST_ARGS) return stop(S_WIDE);
    memcpy(buf, names, 4 * n);
    memset(buf + 2 * n, 0, 64);
    for (u32 i = 0; i < n; i++) if (!(buf[n + i] = lv_param(0x60000000u + i))) return 0;
    if (!(lv = mk_list(buf, 2 * n))) return 0;
    if (n <= 4) { memcpy(G.own_names, names, 4 * n); G.own_n = n; G.own_lv = lv; }
    return lv;
}

static PN int check_decl(u32 id) {
    const Decl *d = &G.env.decls[id];
    u32 lv = 0;
    /* Nothing is in front of a declaration, so a variable that no binder has would be read past the frame. src/
       refuses it before; this is for whoever calls without that. */
    int body = d->kind == K_THM || d->kind == K_DEF || d->kind == K_OPAQUE;
    u64 open = E(d->type)->info;
    if (body) open |= E(d->value)->info;
    if (d->kind == K_REC) for (u32 i = 0; i < d->rec.nrules; i++) open |= E(G.env.rules[d->rec.rules + i].rhs)->info;
#ifdef HC2_THREADS
    if (unlikely(open != 0) && S.streaming) {
        open = stream_info(E(d->type));
        if (body) open |= stream_info(E(d->value));
        if (d->kind == K_REC) for (u32 i = 0; i < d->rec.nrules; i++) open |= stream_info(E(G.env.rules[d->rec.rules + i].rhs));
    }
#endif
    if (unlikely(open != 0)) return stop(S_SHAPE);
    if (d->nparams_u && !(lv = own_universes(G.env.params + d->params, d->nparams_u))) return 0;
    /* The binders that the type and the value have in common are entered once. Those that an earlier
       declaration had in front, with the same universes, are known to be types: `seen` has for each such
       row of binders its last one, and a number to go on with. */
    u32 *root = G.fsp, *g = root, e = d->type, v = d->value, row = lv, ty, l;
    for (u32 n = 0; n < 60 && E(e)->tag == E_PI; n++) {
        const Expr *p = E(e), *q = p;
        if (body && ((q = E(v))->tag != E_LAM || q->b != p->b)) break;
        u64 m = E(p->c)->info | (body ? E(q->c)->info : 0);
        if (unlikely(m & OVER)) {
            m = stream_info(E(p->c)) | (body ? stream_info(E(q->c)) : 0);
            if (m & OVER) break;
        }
        struct Seen *at = G.seen + ((((u64)row << 32 | p->b) * 0x9e3779b97f4a7c15ull ^ (m & 1)) >> 49);
        u32 x = 0;
        if (at->row == row && at->dom == p->b && at->used == (m & 1) && at->next) {
            x = at->x;
            row = at->next;
            if (x) { G.open[LANES + G.scope] = V(x)->b; G.number[G.scope] = V(x)->a; }
        }
        else {
            u32 dom;
            G.fsp = g;
            if (!type_value(p->b, g, lv, &dom)) return 0;
            if ((m & 1) && !(x = mk_local(dom))) return 0;
            if (G.rows == 0xffffffffu) return stop(S_ROOM);
            *at = (struct Seen){row, p->b, m & 1, x, ++G.rows, {0}};
            row = G.rows;
        }
        G.scope += m & 1;
        *--g = x;
        e = p->c;
        v = q->c;
    }
    G.fsp = g;
    if (!(l = type_value(e, g, lv, &ty))) return 0;
    if (d->kind == K_THM && l != L0) return stop(S_TYPE);
    if (body) return check(v, g, lv, ty);
    G.fsp = root;
    G.scope = 0;
    if (d->kind == K_REC)
        for (u32 i = 0; i < d->rec.nrules; i++) if (!infer(G.env.rules[d->rec.rules + i].rhs, root, lv)) return 0;
    return 1;
}

typedef struct Hc2 Hc2;

/* ---- The stack. With OWN_STACK a call too deep touches the guard below it, which is larger than any frame here.
   The kernel then calls on_fault, and that lets the thread go on where on_stack gives S_STACK, with the registers that its
   caller wants back. Whatever was half done in the tables is forgotten: see hc2_check. All other faults go to who had
   the signal before. */
#if OWN_STACK
#define GUARD (1ul << 20)
_Static_assert(2 * STACK_REACH < GUARD, "a probe from a frame that is in the stack is in the guard, not below it");
#define ALT_STACK (1ul << 16)
/* Of this thread, while it checks: the lowest address of the guard, or 0, and where on_stack left the stack of the caller. */
static _Thread_local struct { volatile u64 guard; u64 sp; int alt; } at_work;
static struct sigaction others;
extern const char on_stack_end[] __asm__(HC2_NAME("on_stack_end")) __attribute__((visibility("hidden")));
/* f(x) with the stack that ends at `top`; the one of the caller goes to `sp`. In no function, so that the profile does
   not miss one. */
int on_stack(u32 x, int (*f)(u32), u64 top, u64 *sp) __asm__(HC2_NAME("on_stack")) __attribute__((visibility("hidden")));
__asm__(".pushsection .text\n .hidden " HC2_NAME("on_stack") "\n .globl " HC2_NAME("on_stack") "\n .p2align 4\n .type " HC2_NAME("on_stack") ", @function\n"
        HC2_NAME("on_stack") ":\n pushq %rbp\n pushq %rbx\n pushq %r12\n pushq %r13\n pushq %r14\n pushq %r15\n"
        "movq %rsp, (%rcx)\n movq %rsp, %rbx\n movq %rdx, %rsp\n callq *%rsi\n movq %rbx, %rsp\n"
        ".hidden " HC2_NAME("on_stack_end") "\n .globl " HC2_NAME("on_stack_end") "\n" HC2_NAME("on_stack_end") ":\n"
        "popq %r15\n popq %r14\n popq %r13\n popq %r12\n popq %rbx\n popq %rbp\n retq\n"
        ".size " HC2_NAME("on_stack") ", . - " HC2_NAME("on_stack") "\n .popsection");
static void on_fault(int sig, siginfo_t *info, void *context) {
    if (at_work.guard && info->si_code == SEGV_ACCERR && (u64)info->si_addr - at_work.guard < GUARD) {
        greg_t *r = ((ucontext_t *)context)->uc_mcontext.gregs;
        r[REG_RSP] = at_work.sp;
        r[REG_RIP] = (u64)on_stack_end;
        r[REG_RAX] = -1;
        at_work.guard = 0;
        return;
    }
    if (others.sa_flags & SA_SIGINFO) others.sa_sigaction(sig, info, context);
    else if (others.sa_handler != SIG_DFL && others.sa_handler != SIG_IGN) others.sa_handler(sig);
    else sigaction(sig, &others, 0); /* and it happens again */
}
static int handled;
static void handle_faults(void) {
    struct sigaction a = {.sa_flags = SA_SIGINFO | SA_ONSTACK};
    a.sa_sigaction = on_fault;
    sigemptyset(&a.sa_mask);
    handled = !sigaction(SIGSEGV, 0, &others) && !sigaction(SIGSEGV, &a, 0);
}
/* The handler cannot run on the stack that is full. A thread that has no other one gets one, and keeps it. */
COLD int alt_stack(void) {
    stack_t s;
    if (sigaltstack(0, &s)) return 0;
    if (s.ss_flags & SS_DISABLE) {
        void *p = mmap(0, ALT_STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return 0;
        s = (stack_t){.ss_sp = p, .ss_size = ALT_STACK};
        if (sigaltstack(&s, 0)) { munmap(p, ALT_STACK); return 0; }
    } else if (s.ss_size < 16384) return 0;
    return at_work.alt = 1;
}
static int make_stack(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, handle_faults);
    if (!handled) return 0;
    char *p = mmap(0, GUARD + G.stack_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return 0;
    if (mprotect(p + GUARD, G.stack_bytes, PROT_READ | PROT_WRITE)) { munmap(p, GUARD + G.stack_bytes); return 0; }
    G.stack = p + GUARD;
    return 1;
}
static void free_stack(void) { if (G.stack) munmap(G.stack - GUARD, GUARD + G.stack_bytes); }
static int check_decl_there(u32 id) { return check_decl(id); }
/* From any depth to where on_stack goes on, with what its caller wants back. */
void leave_check(void) {
    if (!at_work.guard) abort();
    __asm__ volatile("movq %0, %%rsp\n\tmovl $-2, %%eax\n\tjmp " HC2_NAME("on_stack_end") :: "r"(at_work.sp));
    __builtin_unreachable();
}
/* Whether the declaration is right. */
static int check_on_stack(u32 id) {
    u64 bytes = G.stack_bytes;
    if (unlikely(!at_work.alt && !alt_stack())) { G.err = S_STACK; return 0; }
#ifdef HC2_FAULTS /* for tests: now and then with too little, so that the fault is anywhere */
    if (G.fewer) bytes = G.fewer;
#endif
    at_work.guard = (u64)G.stack - GUARD;
    int ok = on_stack(id, check_decl_there, (u64)G.stack + bytes, &at_work.sp);
    at_work.guard = 0;
    if (likely(ok >= 0)) return ok;
    if (ok == -2) return 0; /* a stop */
    G.err = S_STACK;
    G.full = 1;
    G.broken = 1;
#ifdef HC2_THREADS
    shared_recover();
#endif
    return 0;
}
#else
static int make_stack(void) { return 1; }
static void free_stack(void) {}
static _Thread_local struct Catch outside;
void leave_check(void) { JUMP(outside.at); }
static int check_on_stack(u32 id) { return MARK(outside.at) ? 0 : check_decl(id); }
#endif
#ifndef HC2_THREADS
static void *take(u64 at, u64 bytes) {
    void *p = mmap((void *)at, bytes + 65536, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) return 0;
    if (p != (void *)at || mprotect(p, bytes, PROT_READ | PROT_WRITE)) { munmap(p, bytes + 65536); return 0; }
    return p;
}
#else /* the worker has reserved all of it, and the places are apart, so what is between them cannot be touched */
static int take(u64 at, u64 bytes) { return !mprotect((void *)at, bytes, PROT_READ | PROT_WRITE); }
#endif
#define OWN_MORE (WIDE ? 1 : 2) /* a worker's own lines, which have values alone: so many halves of its share of those that one thread has */
#ifndef MEMO_SHIFT /* lines for each expression: 2^-n */
#define MEMO_SHIFT (WIDE ? 2 : 4)
#endif
/* And of the small lines 2^n times as many. */
#ifdef HC2_THREADS
#define MEMO4_MORE 2
#else
#define MEMO4_MORE 3
#endif
/* The places in their order, each with 64 KB behind it that nobody can touch. hc2_new keeps to these sizes. */
#define EQS_MOST (1ul << 24)
#define TAB_MOST (2ul << 27)
#define TAB_LEAST (1ul << 23) /* a proof by evaluation can make millions of values, however small the export is */
#define SHORT_MOST (1ul << 24)
/* Mathlib has 8 M constants under different universes and 113 M terms, but other exports have them more often. A place for a
   record has 4 bytes, and twice as many save 0.1% of all instructions there. An Atom has 16. */
#ifdef HC2_THREADS
#define ATOMS_MOST (1ul << 25)
#define ATOMS_FOR(nexprs) power((nexprs) / 4, 1 << 22, ATOMS_MOST)
#else
#define ATOMS_MOST (1ul << 24)
#define ATOMS_FOR(nexprs) power((nexprs) / 8, 1 << 22, ATOMS_MOST)
#endif
#define NO_RECORD_BYTES 128 /* more than any record */
#ifdef HC2_THREADS
#define LINES_MOST (1ul << (WIDE ? 23 : 22)) /* of each worker */
#define PLACES_MOST (1ul << 26) /* of each table of records. A place is only 4 bytes, so these are more than one thread has lines */
#else
#define LINES_MOST (1ul << (WIDE ? 25 : 22)) /* 2^24 would cost 1% more instructions on Mathlib and save 1.1 GB */
#endif
#define APART(a, bytes, b) _Static_assert((int64_t)(a) + (int64_t)(bytes) + 65536 <= (int64_t)(b), "the places are apart")
APART(MEMO_AT, LINES_MOST * 64, WIDE ? TAB_AT : ATOMS_AT);
#ifndef HC2_THREADS
APART(ATOMS_AT, ATOMS_MOST * sizeof(Atom), WIDE ? FACTS_AT : TAB_AT);
#else
APART(MEMO_AT, PLACES_MOST * 4, NO_RECORD_AT);
APART(NO_RECORD_AT, NO_RECORD_BYTES, WIDE ? TAB_AT : ATOMS_AT);
APART(ATOMS_AT, ATOMS_MOST * 4, WIDE ? FACTS_AT : TAB_AT);
APART(VALS_AT, VALS_MAX, RECORDS_AT);
APART(RECORDS_AT, RECORDS_MAX, LEVELS_AT);
#endif
APART(TAB_AT, TAB_MOST * 4, MEMO4_AT);
#if WIDE
APART(FACTS_AT, LINES_MOST * sizeof(Facts), EQS_AT);
#else
APART(MEMO4_AT, SHORT_MOST * 32, EQS_AT);
#ifdef HC2_THREADS
APART(MEMO4_AT, PLACES_MOST * 4, EQS_AT);
#endif
#endif
APART(EQS_AT, EQS_MOST * 8, LV_MEMO_AT);
APART(LV_MEMO_AT, sizeof(Known) << LV_MEMO_BITS, LV_PAIRS_AT);
APART(LV_PAIRS_AT, sizeof(Known) << LV_PAIR_BITS, FIELDS_AT);
APART(FIELDS_AT, FIELDS * sizeof(struct Field), SIDE_AT);
APART(SIDE_AT, SIDE_MOST, SPINES_AT);
APART(SPINES_AT, SPINES_MAX, VALS_AT);
APART(VALS_AT, VALS_MAX, FRAMES_AT - SPARE);
APART(FRAMES_AT, FRAME_WORDS * 4, LEVELS_AT);
APART(LEVELS_AT, LEVELS_MAX, SUP_OF_AT);
APART(SUP_OF_AT, SIDE_MOST, SUPS_AT);
#ifdef HC2_THREADS
APART(SUPS_AT, SUPS_MAX, HIGHEST);
#endif
/* Makes the pages of a place usable and notes it in a list, for which there is room for `most`. */
INLINE int add_place(Range *to, u32 *n, u32 most, u64 at, u64 bytes) {
    bytes = (bytes + 65535) & ~65535ull;
    if (*n == most || !take(at, bytes)) return 0;
    to[(*n)++] = (Range){at, bytes};
    return 1;
}
/* Asks for huge pages at the start of a place, as far as *left allows, which is what src/pages.blood gives: Linux may stall for
   each that it has no free block for. Without them every page of a table is a fault, and mostly two: whoever looks into an empty
   table is given a page of zeros to read, and another to write to. This is for what is used from end to end or filled from its
   start, or it would take more memory. SUP_OF and the frames are neither. */
#define HUGE_LEAST (4ul << 20) /* HUGE_MIN there */
static void ask_huge(u64 *left, u64 at, u64 bytes) {
    if (bytes > *left) bytes = *left & ~65535ull;
    if (bytes >= HUGE_LEAST && !madvise((void *)at, bytes, MADV_HUGEPAGE)) *left -= bytes;
}
/* The same for a table where an entry may be anywhere: only with 32 terms or more for each page, or most pages might stay
   empty. Init, with 100 terms for each page of the constants for all, uses 2 of 3 of those. */
static void ask_huge_table(u64 *left, u64 at, u64 bytes, u64 nexprs) { if (bytes / 4096 <= nexprs / 32) ask_huge(left, at, bytes); }
/* The values, up to where all is forgotten, and the records, which take less than an eighth of what values do. */
static void ask_huge_values(u64 left) {
    u64 some = left / 8;
    left -= some;
    ask_huge(&some, HC2_BASE + SPINES_AT, SPINES_MAX);
    ask_huge(&left, HC2_BASE + VALS_AT, VALS_KEEP);
}
static int place(u64 at, u64 bytes) { return add_place(G.places, &G.nplaces, sizeof G.places / sizeof *G.places, at, bytes); }

/* Memory of zeros straight from the kernel. For calloc malloc may take what was used before, and clear that byte by byte.
   How much it is stands before it. */
static void *fresh(u64 bytes) {
    char *p = mmap(0, bytes + 64, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return 0;
    *(u64 *)p = bytes + 64;
    return p + 64;
}
/* Zeros for a table of `fresh`, or for the first `bytes` of it. memset would do it byte by byte in one instruction, which SDE
   counts as one for each byte, and each worker clears its tables several times in a run. */
static __attribute__((noinline)) void wipe(void *table, u64 bytes) {
    char *p = table, *end = p + bytes;
    __m256i z = _mm256_setzero_si256();
#if WIDE
    __m512i w = _mm512_setzero_si512();
#define WIPE(k) _mm512_storeu_si512(p + 64 * (k), w)
#else
#define WIPE(k) store8((u32 *)(p + 64 * (k)), z); store8((u32 *)(p + 64 * (k) + 32), z)
#endif
    for (; end - p >= 512; p += 512) {
        WIPE(0); WIPE(1); WIPE(2); WIPE(3); WIPE(4); WIPE(5); WIPE(6); WIPE(7);
        __asm__("" : "+r"(p) : : "memory"); /* or Clang makes a memset of it */
    }
    for (; end - p >= 32; p += 32) { store8((u32 *)p, z); __asm__("" : "+r"(p) : : "memory"); }
    while (p < end) { *p++ = 0; __asm__("" : "+r"(p) : : "memory"); }
#undef WIPE
}
static void unfresh(void *p) { if (p) munmap((char *)p - 64, *(u64 *)((char *)p - 64)); }

/* The first value of all, which no table has. Without a type: see type_new. */
static void put_erased(void) { Val *v = (Val *)(HC2_BASE + VALS_AT); v->tag = V_ERASED; v->flags = F_KNOWN; }
/* All that this engine has with ids of values or levels. With HC2_THREADS that is what the worker has of its own, and its part
   of the values is given up: for what is shared see shared_clear. */
void hc2_clear(void) {
    /* Zero pages come back, with HC2_THREADS for `failed` and `seen` too. */
    for (u32 i = 0; i < G.nplaces; i++) if (G.places[i].at != FRAMES - SPARE && madvise((void *)G.places[i].at, G.places[i].bytes, MADV_DONTNEED)) wipe((void *)G.places[i].at, G.places[i].bytes);
#ifndef HC2_THREADS
    ((Atom GS *)OFF(ATOMS_AT))->key = ~0u; /* where 0 and 0 would be found in the empty table. It is that of an odd number, so of no term */
    G.top = VALS_AT + 64;
    put_erased();
    G.spine_top = SPINES_AT + 64;
    if (!G.begins) { /* else they are still as `fresh` gave them */
        wipe(G.lv_tab, 4 * (G.lv_mask + 1ul));
        wipe(G.atom_tab, 4 * (ATOM_MASK + 1ul));
        wipe(G.lv_closed, 4 * (G.env.nlevels + 1));
        wipe(G.failed, 8 * (FAILED_MASK + 1ul));
        wipe(G.seen, SEEN * sizeof *G.seen);
    }
    G.natoms = G.nlv = 0;
    G.lv_top = 8;
#else
    G.top = G.vals_end = G.spine_top = G.spine_end = G.record_top = G.record_end = 0;
#endif
    G.nvals = 0;
    G.rows = (VALS_AT + VALS_MAX) >> 3; /* above all lists of universes, which rows begin with */
    G.own_n = 0;
    G.sup_top = 1;
    G.err = G.full = 0;
#ifndef HC2_THREADS
    if (unlikely(G.last_list == ~0u || G.broken)) { /* no key has the number of a list any more, so they begin again */
        wipe(BIG.lists, sizeof BIG.lists);
        G.last_list = 0;
    }
#else
    /* The numbers begin again when all is forgotten. Until then records have those that were given. */
    u32 epoch = __atomic_load_n(&S.epoch, __ATOMIC_ACQUIRE);
    if (G.epoch && unlikely(G.epoch != epoch || G.broken)) wipe(BIG.lists, sizeof BIG.lists);
    if (G.epoch != epoch) G.last_list = G.list_end = 0;
#endif
    if (unlikely(G.broken)) { /* also what holds no ids, and may be half done */
        wipe(G.fns, (G.env.ndecls + 1) * sizeof *G.fns);
#ifndef HC2_THREADS
        wipe(G.pmask, (G.env.ndecls + 1) * 16);
#endif
        G.npool = 1;
        G.broken = 0;
    }
#ifndef HC2_THREADS
    if (lv_const(0) != L0) abort();
#else
    G.epoch = epoch;
#endif
    G.clears++;
}
#ifdef HC2_THREADS
static void shared_pref_stop(void);
/* All that the workers share. None of them is in a check. */
static void shared_clear(void) {
    if (S.epoch) { /* or nothing was written yet, and all is as the kernel gave it */
        shared_pref_stop();
        for (u32 i = 0; i < S.nplaces; i++) if (madvise((void *)S.places[i].at, S.places[i].bytes, MADV_DONTNEED)) wipe((void *)S.places[i].at, S.places[i].bytes);
        wipe(S.lv_tab, 4 * (S.lv_mask + 1ul));
        wipe(S.atom_tab, 4 * (ATOM_MASK + 1ul));
        wipe(S.lv_closed, 4 * (S.nlevels + 1));
    }
    S.top = VALS_AT + 64;
    put_erased();
    S.spine_top = SPINES_AT + 64;
    S.natoms = 0;
    /* L0 as lv_intern would put it: nothing but zeros, in the first place that a level can have. */
    S.lv_tab[0] = L0;
    S.nlv = 1;
    S.lv_top = 16;
    S.full = 0;
    S.record_top = RECORD_ID(RECORDS_AT);
    S.last_list = 0;
    memset((void *)(HC2_BASE + NO_RECORD_AT), 0xff, NO_RECORD_BYTES); /* no term has that number, nor has any value */
    S.clears++;
    __atomic_store_n(&S.epoch, S.epoch + 1, __ATOMIC_SEQ_CST);
}
static int shared_spent(void) {
    return S.full || *(const volatile u64 *)&S.top > S.keep || *(const volatile u64 *)&S.spine_top > SPINES_AT + SPINES_MAX / 4 * 3;
}
/* Whoever finds that all should be forgotten waits until no worker is in a check. The others wait in shared_enter. */
COLD void shared_forget(void) {
    u32 none = 0;
    if (!__atomic_compare_exchange_n(&S.clearing, &none, 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return;
    while (__atomic_load_n(&S.active, __ATOMIC_SEQ_CST)) sched_yield();
    if (shared_spent()) shared_clear();
    __atomic_store_n(&S.clearing, 0, __ATOMIC_SEQ_CST);
}
/* Before a check, and shared_leave after it: in between nothing is forgotten. */
static void shared_enter(void) {
    for (;;) {
        if (unlikely(shared_spent())) shared_forget();
        if (unlikely(__atomic_load_n(&S.clearing, __ATOMIC_ACQUIRE))) { sched_yield(); continue; }
        __atomic_fetch_add(&S.active, 1, __ATOMIC_SEQ_CST);
        if (likely(!__atomic_load_n(&S.clearing, __ATOMIC_SEQ_CST))) return; /* and all that shared_clear wrote is seen */
        __atomic_fetch_sub(&S.active, 1, __ATOMIC_SEQ_CST);
    }
}
static void shared_leave(void) { __atomic_fetch_sub(&S.active, 1, __ATOMIC_SEQ_CST); }
#endif

static u64 power(u64 n, u64 least, u64 most) { u64 p = least; while (p < n && p < most) p *= 2; return p; }

#ifdef HC2_THREADS
static void shared_free(void);
#endif
void hc2_free(void) {
    if (!G.live) return;
#ifndef HC2_THREADS
    for (u32 i = 0; i < G.nplaces; i++) munmap((void *)G.places[i].at, G.places[i].bytes + 65536);
    unfresh(G.lv_tab); unfresh(G.atom_tab); unfresh(G.atoms); unfresh(G.lv_closed);
    unfresh(G.failed); unfresh(G.pmask);
    unfresh(G.fns); unfresh(G.seen); free(G.pool); unfresh(G.rule_bodies);
#endif /* the worker gives its places back, and with them all of these, see leaner_hc2 */
    free_stack();
#ifdef HC2_THREADS
    pthread_mutex_lock(&shared_users);
    if (!--S.users) shared_free();
    pthread_mutex_unlock(&shared_users);
#endif
    memset(&G, 0, sizeof G);
}

/* Tables that are the same for every engine. */
static void fill_tables(void) {
    for (u32 m = 0; m < 256; m++) {
        u32 k = 0;
        for (u32 i = 0; i < 8; i++) spread_of[m][i] = 0x80000000u;
        for (u32 i = 0; i < 8; i++) if (m >> i & 1) { spread_of[m][i] = k; order_of[m][k++] = i; }
        u32 c = k;
        while (k < 8) order_of[m][k] = k ? order_of[m][k - 1] : 0, k++;
        for (u32 i = 0; i < 8; i++) row_of[m][i] = order_of[m][i];
        if (!c || c > 4) row_of[m][7] |= NOT_FEW;
    }
#if WIDE
    for (u32 i = 0; i < 64; i++) each_var[i] = i + 64;
    for (u32 n = 0; n <= 8; n++) same_bytes[n] = SAME_BYTES(n);
#endif
    for (u32 k = 0; k <= 16; k++) for (u32 i = 0; i < 16; i++) low_words[k][i] = i < k ? ~0u : 0;
}
static pthread_once_t tables_once = PTHREAD_ONCE_INIT;

/* Whether the thread stack is large enough. Its size goes to `stack`. */
static int stack_fits(size_t *stack) {
    pthread_attr_t a;
    void *low;
    if (pthread_getattr_np(pthread_self(), &a)) return 0;
    int bad = pthread_attr_getstack(&a, &low, stack);
    pthread_attr_destroy(&a);
#if !OWN_STACK
    G.stack = (char *)low + *stack - (*stack < STACK_MOST ? *stack : STACK_MOST) + (1ul << 20);
#endif
    return !bad && *stack >= 2ul << 20;
}
/* Whether the tables are such as the engine relies on. */
static int env_tables_fit(const Hc2Env *env) {
    if (env->nexprs > (SIDE_MOST - 65536) / 4) return 0;
#ifdef HC2_EXPRS
    if ((u64)env->exprs != HC2_EXPRS) return 0;
#endif
    /* `atom_new` relies on these. */
    u32 no = env->nlevels >> 31 != 0, high = 0;
    for (u64 i = 0, m = env->nus, l = env->nlevels; i < m; i++) no |= env->us[i] >= (u32)l;
    for (u64 i = 0, m = env->nparams; i < m; i++) high |= env->params[i];
    return !no && !(high >> 31);
}
#ifndef HC2_THREADS
static int env_fits(const Hc2Env *env, size_t *stack) { return env_tables_fit(env) && stack_fits(stack); }
#endif
/* The number of the variable 1. If an export of some size has it at all, it is near the beginning. */
static u32 second_of(const Hc2Env *env) {
    for (u32 i = 0; i < 1u << 16 && i < env->nexprs; i++) if (env->exprs[i].tag == E_BVAR && env->exprs[i].a == 1) return 4 * i;
    return NONE;
}
/* There is one engine at a time for one thread, or with HC2_THREADS one for each worker, which is one of
   `workers`. 0 if there is one already or it finds no place. */
#ifndef HC2_THREADS
Hc2 *hc2_new(const Hc2Env *env, u32 workers) {
    if (G.live) return 0;
    u64 n = env->nexprs;
    size_t size;
    if (!env_fits(env, &size)) return 0;
#if !defined(HC2_FLAT)
    if (syscall(SYS_arch_prctl, ARCH_SET_GS, HC2_BASE)) return 0;
#endif
    memcpy(&G.env, env, sizeof *env);
    G.second = second_of(env);
#if OWN_STACK
    G.stack_bytes = ((size < STACK_MOST ? size : STACK_MOST) - (1ul << 20)) & ~65535ul; /* as deep as the thread could go itself */
#endif
    G.live = 1;
    (void)workers;
    u64 lines = power(n >> MEMO_SHIFT, 1 << 14, LINES_MOST), tab = power(n / 3 * 4, TAB_LEAST / 2, TAB_MOST / 2) * 2, eqs = power(n / 4, 1 << 14, EQS_MOST);
    /* Limit the AVX2 table of short keys to 512 MiB. Keep a power of two for the hash mask. */
    u64 short_lines = lines << MEMO4_MORE;
    if (!WIDE && short_lines > SHORT_MOST) short_lines = SHORT_MOST;
    G.tab_mask = tab - 1;
    G.memo_mask = lines * (WIDE ? 8 : 64) - 1 & ~(WIDE ? 7ull : 63ull);
    G.memo4_mask = short_lines * 32 - 1 & ~31ull;
    G.eqs_mask = eqs - 1;
    u64 atoms_bytes = ATOMS_FOR(n) * sizeof(Atom);
    G.atom_mask = atoms_bytes - 1 & ~15ull;
    G.lv_mask = (1u << 18) - 1;
    G.lv_tab = fresh((u64)(G.lv_mask + 1ul) * 4);
    G.atom_tab = fresh((u64)(ATOM_MASK + 1ul) * 4);
    G.atoms = fresh((u64)(ATOM_MASK + 1ul) * 8);
    G.lv_closed = fresh((u64)(env->nlevels + 1) * 4);
    G.failed = fresh((u64)(FAILED_MASK + 1ul) * 8);
    G.fns = fresh((u64)(env->ndecls + 1) * sizeof *G.fns);
    G.pool = malloc(4 * POOL);
    G.rule_bodies = fresh((u64)(env->nrules + 1) * 4);
    G.seen = fresh((u64)(SEEN) * sizeof *G.seen);
    G.npool = 1;
    G.pmask = fresh((u64)(env->ndecls + 1) * 16);
    if (!G.lv_tab || !G.atom_tab || !G.atoms || !G.lv_closed || !G.failed || !G.pmask
        || !G.fns || !G.seen || !G.pool || !G.rule_bodies || !make_stack()
        || !place(HC2_BASE + VALS_AT, VALS_MAX) || !place(HC2_BASE + TAB_AT, tab * 4) || !place(HC2_BASE + MEMO_AT, lines * 64)
        || !(WIDE ? place(HC2_BASE + FACTS_AT, lines * sizeof(Facts)) : place(HC2_BASE + MEMO4_AT, short_lines * 32)) || !place(HC2_BASE + EQS_AT, eqs * 8) || !place(HC2_BASE + SPINES_AT, SPINES_MAX)
        || !place(HC2_BASE + ATOMS_AT, atoms_bytes) || !place(HC2_BASE + LV_MEMO_AT, sizeof(Known) << LV_MEMO_BITS) || !place(HC2_BASE + LV_PAIRS_AT, sizeof(Known) << LV_PAIR_BITS) || !place(HC2_BASE + FIELDS_AT, FIELDS * sizeof(struct Field)) || !place(HC2_BASE + SIDE_AT, SIDE_BYTES(n)) || !place(FRAMES - SPARE, SPARE + FRAME_WORDS * 4) || !place(LEVELS, LEVELS_MAX)
        || !place(SUP_OF, n * 4 + 64) || !place(SUPS, SUPS_MAX)) {
        hc2_free();
        return 0;
    }
    u64 huge = env->huge;
    ask_huge_table(&huge, HC2_BASE + TAB_AT, tab * 4, n);
    ask_huge_table(&huge, HC2_BASE + MEMO_AT, lines * 64, n);
    if (WIDE) ask_huge_table(&huge, HC2_BASE + FACTS_AT, lines * sizeof(Facts), n);
    else ask_huge_table(&huge, HC2_BASE + MEMO4_AT, short_lines * 32, n);
    ask_huge_table(&huge, HC2_BASE + EQS_AT, eqs * 8, n);
    ask_huge_table(&huge, HC2_BASE + ATOMS_AT, atoms_bytes, n);
    ask_huge_table(&huge, HC2_BASE + LV_MEMO_AT, sizeof(Known) << LV_MEMO_BITS, n);
    ask_huge(&huge, HC2_BASE + SIDE_AT, SIDE_BYTES(n));
    ask_huge_values(huge);
    pthread_once(&tables_once, fill_tables);
    G.begins = 1;
    hc2_clear();
    G.begins = 0;
    G.clears = 0;
    return (Hc2 *)&G;
}
#else
/* ---- For which declarations a worker may read what the others have found. It reads the values of terms that others
   have looked at, and those do not ask again whether a constant in them may be seen. So a declaration is only checked
   here if no term that it can come to names a declaration that is not before it. A term is made of terms before it,
   so all that it can come to are not after the last term of the declarations up to it, as they are: its own, and those
   of every declaration before it, whose types and values it may unfold. Of all terms up to there, each constant and
   each projection has to name a declaration before this one. Then it does not matter who was first. What is not safe
   is left to src/, and so is one before a declaration that the engine knows by itself, like Nat. */
static u64 last_of(const u32 *known, u32 n) {
    u64 last = 0;
    for (u32 i = 0; i < n; i++) if (known[i] != NONE && known[i] + 1ull > last) last = known[i] + 1ull;
    return last;
}
/* What a term with each tag names, as last_of says it, but for a constant and a projection. */
static void names_by_tag(const Hc2Env *env, u64 *by_tag) {
    /* A literal names what the engine makes of it: a number Nat and its constructors, a text those and all that a text is made of. */
    u32 for_nat[] = {env->nat, env->zero, env->succ};
    u32 for_text[] = {env->nat, env->zero, env->succ, env->string, env->of_list, env->chr, env->chr_of, env->cons, env->nil, env->bytes_mk,
                      env->byte, env->byte_of, env->array_mk};
    memset(by_tag, 0, 16 * sizeof *by_tag);
    by_tag[E_NAT] = by_tag[E_BIG] = last_of(for_nat, 3);
    by_tag[E_STR] = last_of(for_text, sizeof for_text / sizeof *for_text);
}
/* One more than the declaration that a term names, or 0 for none: if there is no such declaration that is one more than any. */
INLINE u64 name_of(const Hc2Env *env, const Expr *e, const u64 *by_tag) {
    if (e->tag != E_CONST && e->tag != E_PROJ) return by_tag[e->tag & 15];
    return (e->a < env->nnames ? env->by_name[e->a] : NONE) + 1ull;
}
#if WIDE
/* The last declaration that the terms before `at` name, in each lane apart, and what each of the 32 from there on names, if they
   name anything: most do not. A term that names none is like one that names declaration 0, see shared_safe, and one that names
   what is no declaration is above all. What does not change is kept here, as Clang loads constants in the loop. */
#define BY_NAME (1u << 31)
typedef struct { __m512i last, next[2], each, by_tag, nnames; const u32 *by_name; const Expr *at, *tail, *end; int some; } Named;
/* The declaration that `next` has for BY_NAME, of the 16 terms from `at` on. */
INLINE __m512i names_of(const Named *all, __m512i d, const Expr *at) {
    __m512i zero = _mm512_setzero_si512();
    __mmask16 is = _mm512_cmpeq_epi32_mask(d, _mm512_set1_epi32((int)BY_NAME));
    __m512i name = _mm512_mask_i32gather_epi32(zero, is, all->each, &at->a, 4);
    return _mm512_mask_i32gather_epi32(d, _mm512_mask_cmplt_epu32_mask(is, name, all->nnames), name, all->by_name, 4); /* or still BY_NAME */
}
INLINE void names_next(Named *all) {
    __m512i tag[2], zero = _mm512_setzero_si512(); /* the lowest 4 bits of each lane count */
    _Static_assert(offsetof(Expr, tag) == offsetof(Expr, arg) + 2 && offsetof(Expr, tag) + 2 == sizeof(Expr) && E_PROJ < 16, "see here");
    for (u32 i = 0; i < 2; i++) {
        const Expr *at = all->at + 16 * i;
        if (likely(all->at < all->tail)) tag[i] = _mm512_mask_i32gather_epi32(zero, 0xffff, all->each, &at->tag, 4); /* and 2 bytes of the term after it */
        else { /* what is after the last term is like an E_BVAR */
            __mmask16 some = all->end > at ? _bzhi_u32(0xffff, all->end - at < 16 ? all->end - at : 16) : 0;
            tag[i] = _mm512_srli_epi32(_mm512_mask_i32gather_epi32(zero, some, all->each, &at->arg, 4), 16);
        }
    }
    __m512i d = _mm512_permutexvar_epi32(tag[0], all->by_tag), e = _mm512_permutexvar_epi32(tag[1], all->by_tag), any = _mm512_or_si512(d, e);
    all->some = _mm512_test_epi32_mask(any, any) != 0;
    if (likely(!all->some)) return;
    all->next[0] = names_of(all, d, all->at);
    all->next[1] = names_of(all, e, all->at + 16);
}
/* The last that those before `top` name, which is never less than it was. */
INLINE __m512i names_to(Named *all, const Expr *top) {
    while (all->at + 32 <= top) {
        if (all->some) all->last = _mm512_max_epu32(all->last, _mm512_max_epu32(all->next[0], all->next[1]));
        do {
            all->at += 32;
            names_next(all);
        } while (likely(!all->some) && all->at + 32 <= top);
    }
    if (likely(!all->some)) return all->last;
    u32 below = _bzhi_u32(~0u, top - all->at);
    __m512i last = _mm512_mask_max_epu32(all->last, (__mmask16)below, all->last, all->next[0]);
    return _mm512_mask_max_epu32(last, (__mmask16)(below >> 16), last, all->next[1]);
}
#endif
static void shared_safe(const Hc2Env *env) {
    const Expr *ex = env->exprs;
    u64 n = env->nexprs, top = 0, first = 0, by_tag[16];
    u64 some = 0, seen = 0; /* whether the terms before `seen` name anything, as nothing is before the first number in the order */
    int late = 0;
    names_by_tag(env, by_tag);
#if WIDE
    u32 tags[16];
    for (u32 i = 0; i < 16; i++) tags[i] = i == E_CONST || i == E_PROJ ? BY_NAME : by_tag[i] ? (u32)by_tag[i] - 1 : 0;
    if (!n || env->nnames >> 31 || env->ndecls >> 31) return; /* BY_NAME is above all of them */
    Named all = {.each = _mm512_setr_epi32(0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120),
                 .by_tag = _mm512_loadu_si512(tags), .nnames = _mm512_set1_epi32((int)env->nnames),
                 .by_name = env->by_name, .at = ex, .tail = ex + (n - 1 & ~31ull), .end = ex + n};
    __asm__("" : "+v"(all.each), "+v"(all.by_tag), "+v"(all.nnames));
    names_next(&all);
    /* Whether none is `end` or after it. */
#define ALL_BEFORE(end) (!_mm512_cmpge_epu32_mask(named, _mm512_set1_epi32((int)(end))))
#else
    const __m256i each = _mm256_setr_epi32(0, 8, 16, 24, 32, 40, 48, 56);
    u64 at = 0, named = 0;
#define ALL_BEFORE(end) (named <= (end))
#endif
    for (u64 d = 0; d < env->ndecls; d++) {
        const Decl *x = &env->decls[d];
        u64 a = x->type, b = x->kind == K_DEF || x->kind == K_THM || x->kind == K_OPAQUE ? x->value : a, last = a > b ? a : b;
        if (unlikely((a | b) % 4 || last / 4 >= n || (d && x->order < x[-1].order))) return; /* nothing from here on */
        if (last / 4 >= top) top = last / 4 + 1;
        if (x->kind == K_REC) {
            if ((u64)x->rec.rules + x->rec.nrules > env->nrules) return;
            for (u32 i = 0; i < x->rec.nrules; i++) {
                u64 r = env->rules[x->rec.rules + i].rhs;
                if (r % 4 || r / 4 >= n) return;
                if (r / 4 >= top) top = r / 4 + 1;
            }
        }
#if WIDE
        __m512i named = names_to(&all, ex + top);
#else
#define NAMES(i) do { u64 c_ = name_of(env, &ex[i], by_tag); if (c_ > named) named = c_; } while (0)
        for (; at + 8 <= top; at += 8) {
            __m256i w = _mm256_i32gather_epi32((const int *)&ex[at].arg, each, 4);
            __m256i tag = _mm256_and_si256(_mm256_srli_epi32(w, 16), _mm256_set1_epi32(0xff));
            /* a constant, or from E_NAT on: a literal or a projection */
            __m256i is = _mm256_or_si256(_mm256_cmpeq_epi32(tag, _mm256_set1_epi32(E_CONST)), _mm256_cmpgt_epi32(tag, _mm256_set1_epi32(E_NAT - 1)));
            for (u32 m = _mm256_movemask_ps(_mm256_castsi256_ps(is)); m; m &= m - 1) NAMES(at + __builtin_ctz(m));
        }
        for (; at < top; at++) if (ex[at].tag == E_CONST || ex[at].tag >= E_NAT) NAMES(at);
#undef NAMES
#endif
        /* A constructor or recursor sees all that have its number in the order, any other all before the first of them. */
        if (d && x[-1].order != x->order) first = d;
        if (x->kind == K_CTOR || x->kind == K_REC) late = 1;
        else if (likely(first)) S.safe[d] = ALL_BEFORE(first);
        else {
            for (; seen < top; seen++) some |= name_of(env, &ex[seen], by_tag);
            S.safe[d] = !some;
        }
        if (late && (d + 1 == env->ndecls || x[1].order != x->order)) {
            u8 safe = ALL_BEFORE(d + 1);
            for (u64 k = first; k <= d; k++) if (env->decls[k].kind == K_CTOR || env->decls[k].kind == K_REC) S.safe[k] = safe;
            late = 0;
        }
    }
#undef ALL_BEFORE
#ifdef HC2_REPORT
    u64 safe = 0;
    for (u64 k = 0; k < env->ndecls; k++) safe += S.safe[k];
    fprintf(stderr, "hc2: %lu of %lu declarations are safe\n", safe, env->ndecls);
#endif
}
/* How many declarations the declaration `decl` sees, if `max_order` is what shared_safe takes it to be; or NONE. */
static u32 seen_by(u32 decl, u32 max_order) {
    const Decl *x = &G.env.decls[decl];
    int late = x->kind == K_CTOR || x->kind == K_REC;
    if ((u64)max_order + !late != x->order) return NONE;
    u32 v = decl;
    if (late) while (v < G.env.ndecls && G.env.decls[v].order == x->order) v++;
    else while (v && G.env.decls[v - 1].order == x->order) v--;
    return v;
}
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
typedef struct { u64 at, bytes; } PrefRange;
static PrefRange pref_ranges[6];
static void *shared_pref_worker(void *arg) {
    const PrefRange r = *(const PrefRange *)arg;
    const u64 step = 16ul << 20;
    for (u64 off = 0; off < r.bytes; off += step) {
        if (__atomic_load_n(&S.pref_stop, __ATOMIC_RELAXED)) break;
        u64 len = r.bytes - off < step ? r.bytes - off : step;
        madvise((void *)(r.at + off), len, MADV_POPULATE_WRITE);
    }
    return 0;
}
static void shared_pref_stop(void) {
    if (!S.npref) return;
    __atomic_store_n(&S.pref_stop, 1, __ATOMIC_RELAXED);
    for (u32 i = 0; i < S.npref; i++) pthread_join(S.pref_th[i], 0);
    S.npref = 0;
}
/* Parallel slice of shared_safe: assumes earlier slices named nothing >= d0, and reports the max
   declaration named in exprs[top0..top1) so the caller verifies that assumption and falls back to
   serial shared_safe if any forward reference crossed a slice boundary. */
typedef struct {
    const Hc2Env *env;
    const u64 *by_tag;
    u64 d0, d1, top0, top1;
    u64 max_named;
} SafeSlice;
static void *safe_slice_run(void *arg) {
    SafeSlice *s = (SafeSlice *)arg;
    const Hc2Env *env = s->env;
    const Expr *ex = env->exprs;
    const u64 *by_tag = s->by_tag;
    u64 top = s->top0, first = s->d0, some = 0, seen_i = 0;
    int late = 0;
#if WIDE
    u32 tags[16];
    for (u32 i = 0; i < 16; i++) tags[i] = i == E_CONST || i == E_PROJ ? BY_NAME : by_tag[i] ? (u32)by_tag[i] - 1 : 0;
    u64 slice_n = s->top1 - s->top0;
    Named all = {.each = _mm512_setr_epi32(0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120),
                 .by_tag = _mm512_loadu_si512(tags), .nnames = _mm512_set1_epi32((int)env->nnames),
                 .by_name = env->by_name, .at = ex + s->top0,
                 .tail = slice_n ? ex + s->top0 + ((slice_n - 1) & ~31ull) : ex + s->top0, .end = ex + s->top1};
    __asm__("" : "+v"(all.each), "+v"(all.by_tag), "+v"(all.nnames));
    if (slice_n) names_next(&all);
    __m512i named = _mm512_setzero_si512();
#define SLICE_BEFORE(end) (!_mm512_cmpge_epu32_mask(named, _mm512_set1_epi32((int)(end))))
#else
    const __m256i each = _mm256_setr_epi32(0, 8, 16, 24, 32, 40, 48, 56);
    u64 cur = s->top0, named = 0;
#define SLICE_BEFORE(end) (named <= (end))
#endif
    for (u64 d = s->d0; d < s->d1; d++) {
        const Decl *x = &env->decls[d];
        u64 a = x->type, b = x->kind == K_DEF || x->kind == K_THM || x->kind == K_OPAQUE ? x->value : a, last = a > b ? a : b;
        if (last / 4 >= top) top = last / 4 + 1;
        if (x->kind == K_REC) {
            for (u32 i = 0; i < x->rec.nrules; i++) {
                u64 r = env->rules[x->rec.rules + i].rhs;
                if (r / 4 >= top) top = r / 4 + 1;
            }
        }
#if WIDE
        named = slice_n ? names_to(&all, ex + top) : _mm512_setzero_si512();
#else
#define SNAMES(i) do { u64 c_ = name_of(env, &ex[i], by_tag); if (c_ > named) named = c_; } while (0)
        for (; cur + 8 <= top; cur += 8) {
            __m256i w = _mm256_i32gather_epi32((const int *)&ex[cur].arg, each, 4);
            __m256i tag = _mm256_and_si256(_mm256_srli_epi32(w, 16), _mm256_set1_epi32(0xff));
            __m256i is = _mm256_or_si256(_mm256_cmpeq_epi32(tag, _mm256_set1_epi32(E_CONST)), _mm256_cmpgt_epi32(tag, _mm256_set1_epi32(E_NAT - 1)));
            for (u32 m = _mm256_movemask_ps(_mm256_castsi256_ps(is)); m; m &= m - 1) SNAMES(cur + __builtin_ctz(m));
        }
        for (; cur < top; cur++) if (ex[cur].tag == E_CONST || ex[cur].tag >= E_NAT) SNAMES(cur);
#undef SNAMES
#endif
        if (d > s->d0 && x[-1].order != x->order) first = d;
        if (x->kind == K_CTOR || x->kind == K_REC) late = 1;
        else if (likely(first)) S.safe[d] = SLICE_BEFORE(first);
        else {
            for (; seen_i < top; seen_i++) some |= name_of(env, &ex[seen_i], by_tag);
            S.safe[d] = !some;
        }
        if (late && (d + 1 == s->d1 || x[1].order != x->order)) {
            u8 safe = SLICE_BEFORE(d + 1);
            for (u64 k = first; k <= d; k++) if (env->decls[k].kind == K_CTOR || env->decls[k].kind == K_REC) S.safe[k] = safe;
            late = 0;
        }
    }
#if WIDE
    if (slice_n) named = names_to(&all, ex + s->top1);
    u32 lanes[16], mx = 0;
    _mm512_storeu_si512(lanes, named);
    for (int i = 0; i < 16; i++) if (lanes[i] > mx) mx = lanes[i];
    s->max_named = slice_n ? (u64)mx + 1 : 0; /* upper bound matching 1-based name_of */
#else
    for (; cur < s->top1; cur++) if (ex[cur].tag == E_CONST || ex[cur].tag >= E_NAT) {
        u64 c_ = name_of(env, &ex[cur], by_tag);
        if (c_ > named) named = c_;
    }
    s->max_named = named;
#endif
#undef SLICE_BEFORE
    return 0;
}
static void shared_safe_parallel(const Hc2Env *env, u32 workers) {
    u64 n = env->nexprs, nd = env->ndecls;
    if (workers <= 1 || n < (1ull << 18) || nd < 4096 || env->nnames >> 31 || nd >> 31) {
        shared_safe(env);
        return;
    }
    u32 nw = workers > 8 ? 8 : workers;
    u64 by_tag[16];
    names_by_tag(env, by_tag);
    SafeSlice sl[8];
    u64 d0 = 0, top = 0;
    u32 used = 0;
    for (u32 w = 0; w < nw && d0 < nd; w++) {
        u64 d1 = (w + 1 == nw) ? nd : nd * (w + 1) / nw;
        while (d1 < nd && env->decls[d1].order == env->decls[d1 - 1].order) d1++;
        u64 prev_top = top;
        for (u64 d = d0; d < d1; d++) {
            const Decl *x = &env->decls[d];
            u64 a = x->type, b = x->kind == K_DEF || x->kind == K_THM || x->kind == K_OPAQUE ? x->value : a, last = a > b ? a : b;
            if (unlikely((a | b) % 4 || last / 4 >= n || (d && x->order < x[-1].order))) {
                shared_safe(env);
                return;
            }
            if (last / 4 >= top) top = last / 4 + 1;
            if (x->kind == K_REC) {
                if ((u64)x->rec.rules + x->rec.nrules > env->nrules) { shared_safe(env); return; }
                for (u32 i = 0; i < x->rec.nrules; i++) {
                    u64 r = env->rules[x->rec.rules + i].rhs;
                    if (r % 4 || r / 4 >= n) { shared_safe(env); return; }
                    if (r / 4 >= top) top = r / 4 + 1;
                }
            }
        }
        sl[used++] = (SafeSlice){env, by_tag, d0, d1, prev_top, top, 0};
        d0 = d1;
    }
    pthread_t th[8];
    for (u32 w = 1; w < used; w++) pthread_create(&th[w], 0, safe_slice_run, &sl[w]);
    safe_slice_run(&sl[0]);
    for (u32 w = 1; w < used; w++) pthread_join(th[w], 0);
    u64 pref = 0;
    for (u32 w = 0; w < used; w++) {
        if (w > 0 && pref > sl[w].d0) {
            memset(S.safe, 0, nd);
            shared_safe(env);
            return;
        }
        if (sl[w].max_named > pref) pref = sl[w].max_named;
    }
}
static int shared_place(u64 at, u64 bytes) { return add_place(S.places, &S.nplaces, sizeof S.places / sizeof *S.places, at, bytes); }
#define RESERVED ((u64)(HIGHEST - LOWEST))
static void shared_free(void) {
    shared_pref_stop();
    if (S.live) munmap((void *)(HC2_BASE + LOWEST), RESERVED);
    unfresh(S.lv_tab); unfresh(S.atom_tab); unfresh(S.atoms); unfresh(S.lv_closed); unfresh(S.safe); unfresh(S.pmask);
    unfresh(S.st_decls); unfresh(S.st_levels); unfresh(S.st_us); unfresh(S.st_params); unfresh(S.st_rules);
    unfresh(S.st_by_name); unfresh(S.st_big_offs); unfresh(S.st_big_data); unfresh(S.st_text_offs); unfresh(S.st_text_data);
    unfresh(S.st_deferred);
    memset(&S, 0, sizeof S);
}
#if defined(HC2_REPORT) && defined(HC2_COUNT)
static u64 all_counts[32];
static void say_counts(void) {
    for (u32 i = 0; i < 32; i++) __atomic_fetch_add(&all_counts[i], G.count[i], __ATOMIC_RELAXED);
    __atomic_fetch_add(&all_counts[31], G.nvals, __ATOMIC_RELAXED);
}
__attribute__((destructor)) static void say_all_counts(void) {
    if (G.live) say_counts();
    static const char *names[] = {"find", "ev_app", "miss_of", "unfold", "eq_new", "infer_app", "check_arg", "", "type_new", "core_steps", "", "atom_new", "make_spine"};
    fprintf(stderr, "hc2 counts:");
    for (u32 i = 0; i < sizeof names / sizeof *names; i++) if (*names[i]) fprintf(stderr, " %s %lu", names[i], all_counts[i]);
    fprintf(stderr, " values %lu\n", all_counts[31]);
}
#endif
#ifdef HC2_REPORT
__attribute__((destructor)) static void say_shared(void) {
    if (S.live && S.users) fprintf(stderr, "hc2: at the end %lu MB values, %lu MB spines, %lu values of the main thread\n", (u64)(S.top - VALS_AT) >> 20, (u64)(S.spine_top - SPINES_AT) >> 20, G.nvals);
}
#endif
/* With `shared_users` held. */
static int shared_new(const Hc2Env *env, u32 workers) {
    u64 n = env->nexprs;
    u64 size_n = S.streaming && S.st_est_exprs ? S.st_est_exprs : n;
#ifdef HC2_FLAT
    char *all = mmap(0, RESERVED, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (all == MAP_FAILED) return 0;
    shared_base = (u64)all - LOWEST;
#else
    char *want = (char *)(HC2_BASE + LOWEST);
    char *all = mmap(want, RESERVED, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (all == MAP_FAILED) return 0;
    if (all != want) { munmap(all, RESERVED); return 0; }
#endif
    S.live = 1;
    u64 tab = power(size_n / 3 * 4, TAB_LEAST / 2, TAB_MOST / 2) * 2, eqs = power(size_n / 4, 1 << 14, EQS_MOST);
    S.tab_mask = tab - 1;
    S.eqs_mask = eqs - 1;
    S.lv_mask = (1u << 18) - 1;
    u64 places = power(size_n / 2, 1 << 14, PLACES_MOST), places4 = WIDE ? 0 : places;
    S.places_bytes = places * 4;
    S.places4_bytes = places4 * 4;
    S.atoms_bytes = ATOMS_FOR(size_n) * 4;
    S.nlevels = env->nlevels;
    S.lv_tab = fresh((u64)(S.lv_mask + 1ul) * 4);
    S.atom_tab = fresh((u64)(ATOM_MASK + 1ul) * 4);
    S.atoms = fresh((u64)(ATOM_MASK + 1ul) * 8);
    S.lv_closed = fresh((u64)(env->nlevels + 1) * 4);
    S.safe = fresh((u64)(env->ndecls + 1) * 1);
    S.pmask = fresh((u64)(env->ndecls + 1) * 16);
    if (!S.lv_tab || !S.atom_tab || !S.atoms || !S.lv_closed || !S.safe || !S.pmask
        || !shared_place(HC2_BASE + VALS_AT, VALS_MAX) || !shared_place(HC2_BASE + TAB_AT, tab * 4) || !shared_place(HC2_BASE + EQS_AT, eqs * 8)
        || !shared_place(HC2_BASE + SPINES_AT, SPINES_MAX) || !shared_place(HC2_BASE + SIDE_AT, SIDE_BYTES(n)) || !shared_place(LEVELS, LEVELS_MAX)
        || !shared_place(HC2_BASE + ATOMS_AT, S.atoms_bytes) || !shared_place(HC2_BASE + MEMO_AT, S.places_bytes) || (S.places4_bytes && !shared_place(HC2_BASE + MEMO4_AT, S.places4_bytes))
        || !shared_place(HC2_BASE + NO_RECORD_AT, NO_RECORD_BYTES) || !shared_place(HC2_BASE + RECORDS_AT, RECORDS_MAX)) {
        shared_free();
        return 0;
    }
    /* Every value has 32 bytes or more, so the table is never more than 7/8 full. */
    u64 most = VALS_AT + 64 + 32 * (S.tab_mask / 8 * 7), end = VALS_AT + VALS_MAX - 4096;
    S.vals_most = most < end ? most : end;
    S.keep = VALS_AT + (S.vals_most - VALS_AT) / 4 * 3;
    if (S.keep > VALS_AT + VALS_KEEP) S.keep = VALS_AT + VALS_KEEP;
    u64 huge = env->huge;
    ask_huge_table(&huge, HC2_BASE + TAB_AT, tab * 4, size_n);
    ask_huge_table(&huge, HC2_BASE + MEMO_AT, S.places_bytes, size_n);
    if (S.places4_bytes) ask_huge_table(&huge, HC2_BASE + MEMO4_AT, S.places4_bytes, size_n);
    ask_huge_table(&huge, HC2_BASE + ATOMS_AT, S.atoms_bytes, size_n);
    ask_huge_table(&huge, HC2_BASE + EQS_AT, eqs * 8, size_n);
    ask_huge(&huge, HC2_BASE + SIDE_AT, SIDE_BYTES(size_n));
    S.own_huge = huge / 4 / workers;
    huge -= S.own_huge * workers;
    ask_huge_values(huge);
    S.part = 1 << 18;
    S.spine_part = 1 << 16;
    shared_clear();
    S.clears = 0;
    S.pref_stop = 0;
    S.npref = 0;
    if (!S.streaming) {
        shared_safe_parallel(env, workers);
        if (workers > 1 && n >= (1ull << 20)) {
            PrefRange list[6] = {
                {HC2_BASE + TAB_AT, tab * 4},
                {HC2_BASE + MEMO_AT, S.places_bytes},
                {HC2_BASE + MEMO4_AT, S.places4_bytes},
                {HC2_BASE + ATOMS_AT, S.atoms_bytes},
                {HC2_BASE + EQS_AT, eqs * 8},
                {HC2_BASE + SIDE_AT, SIDE_BYTES(n)},
            };
            for (int i = 0; i < 6; i++) if (list[i].bytes >= (4ul << 20)) {
                pref_ranges[S.npref] = list[i];
                if (!pthread_create(&S.pref_th[S.npref], 0, shared_pref_worker, &pref_ranges[S.npref])) S.npref++;
            }
        }
    } else if (workers > 1 && size_n >= (1ull << 20)) {
        u64 side_n = size_n < n ? size_n : n;
        PrefRange list[6] = {
            {HC2_BASE + TAB_AT, tab * 4},
            {HC2_BASE + MEMO_AT, S.places_bytes},
            {HC2_BASE + MEMO4_AT, S.places4_bytes},
            {HC2_BASE + ATOMS_AT, S.atoms_bytes},
            {HC2_BASE + EQS_AT, eqs * 8},
            {HC2_BASE + SIDE_AT, SIDE_BYTES(side_n)},
        };
        S.st_npref = 0;
        S.st_pref_total = 0;
        S.st_pref_next = 0;
        for (int i = 0; i < 6; i++) if (list[i].bytes >= (4ul << 20)) {
            u64 ch = (list[i].bytes + (16ul << 20) - 1) / (16ul << 20);
            S.st_pref[S.st_npref].addr = list[i].at;
            S.st_pref[S.st_npref].bytes = list[i].bytes;
            S.st_pref[S.st_npref].chunks = ch;
            S.st_npref++;
            S.st_pref_total += (u32)ch;
        }
    }
    S.nexprs = n; S.ndecls = env->ndecls; S.exprs = env->exprs; S.decls = env->decls;
    S.us = env->us; S.nus = env->nus; S.params = env->params; S.nparams = env->nparams;
    return 1;
}
/* What a worker has besides its tables. The range that it reserved has room where what is for all has its values.
   hc2_clear empties the first two. The others are cleared here, although the pages that leaner_hc2 has just mapped are zero. */
static int own_state(const Hc2Env *env) {
    struct { void *to; u64 bytes; int empties; } all[] = {
        {&G.failed, 8 * (FAILED_MASK + 1ul), 1}, {&G.seen, SEEN * sizeof *G.seen, 1}, {&G.big, sizeof *G.big, 0},
        {&G.fns, (env->ndecls + 1) * sizeof *G.fns, 0},
        {&G.pool, 4 * POOL, 0}, {&G.rule_bodies, (env->nrules + 1) * 4, 0}};
    u64 at = OWN_BASE + STATE_AT;
    for (u32 i = 0; i < sizeof all / sizeof *all; i++) {
        u64 bytes = (all[i].bytes + 65535) & ~65535ull;
        if (bytes > VALS_MAX || at + bytes + 65536 > OWN_BASE + STATE_AT + VALS_MAX) return 0;
        if (!(all[i].empties ? place(at, bytes) : take(at, bytes))) return 0;
        if (!all[i].empties && madvise((void *)at, bytes, MADV_DONTNEED)) wipe((void *)at, bytes);
        memcpy(all[i].to, &at, sizeof at);
        at += bytes + 65536; /* what is between them cannot be touched */
    }
    return 1;
}
Hc2 *hc2_new(const Hc2Env *env, u32 workers) {
    static u32 wids;
    if (G.live) return 0;
    u64 n = env->nexprs;
    size_t size;
    if (!stack_fits(&size)) return 0;
    if (!workers) workers = 1;
    pthread_mutex_lock(&shared_users);
    int ok = S.live
        ? S.nexprs == n && S.ndecls == env->ndecls && S.exprs == env->exprs && S.decls == env->decls
          && S.us == env->us && S.nus == env->nus && S.params == env->params && S.nparams == env->nparams
        : env_tables_fit(env) && shared_new(env, workers);
    if (ok) {
        S.users++;
        if (!++wids) wids = 1;
        G.wid = wids;
    }
    pthread_mutex_unlock(&shared_users);
    if (!ok) return 0;
    memcpy(&G.env, env, sizeof *env);
    G.second = second_of(env);
#if OWN_STACK
    G.stack_bytes = ((size < STACK_MOST ? size : STACK_MOST) - (1ul << 20)) & ~65535ul; /* as deep as the thread could go itself */
#endif
    G.live = 1;
    G.frame_low = (u32 *)FRAMES + 4096;
    /* The tables that forget are for the terms that this worker meets, which is its share of them and some more. */
    u64 size_n = S.streaming && S.st_est_exprs ? S.st_est_exprs : n;
    u64 lines = power((size_n >> MEMO_SHIFT) / workers / 2 * OWN_MORE, 1 << 14, LINES_MOST);
    u64 short_lines = lines << MEMO4_MORE;
    if (!WIDE && short_lines > SHORT_MOST) short_lines = SHORT_MOST;
    G.tab_mask = S.tab_mask;
    G.eqs_mask = S.eqs_mask;
    G.memo_mask = S.places_bytes - 1 & ~3ull;
    G.memo4_mask = S.places4_bytes - 1 & ~3ull;
    G.atom_mask = S.atoms_bytes - 1 & ~3ull;
    G.own_mask = lines * (WIDE ? 8 : 64) - 1 & ~(WIDE ? 7ull : 63ull);
    G.own4_mask = short_lines * 32 - 1 & ~31ull;
    G.lv_mask = S.lv_mask;
    G.lv_tab = S.lv_tab;
    G.atom_tab = S.atom_tab;
    G.atoms = S.atoms;
    G.lv_closed = S.lv_closed;
    G.pmask = S.pmask;
    G.npool = 1;
    if (!own_state(env) || !make_stack()
        || !place(OWN_BASE + MEMO_AT, lines * 64) || !(WIDE ? place(OWN_BASE + FACTS_AT, lines * sizeof(Facts)) : place(OWN_BASE + MEMO4_AT, short_lines * 32))
        || !place(OWN_BASE + LV_MEMO_AT, sizeof(Known) << LV_MEMO_BITS)
        || !place(OWN_BASE + LV_PAIRS_AT, sizeof(Known) << LV_PAIR_BITS) || !place(OWN_BASE + FIELDS_AT, FIELDS * sizeof(struct Field))
        || !place(FRAMES - SPARE, SPARE + FRAME_WORDS * 4) || !place(SUP_OF, n * 4 + 64) || !place(SUPS, SUPS_MAX)) {
        hc2_free();
        return 0;
    }
    u64 huge = S.own_huge;
    ask_huge_table(&huge, OWN_BASE + MEMO_AT, lines * 64, n / workers);
    if (WIDE) ask_huge_table(&huge, OWN_BASE + FACTS_AT, lines * sizeof(Facts), n / workers);
    else ask_huge_table(&huge, OWN_BASE + MEMO4_AT, short_lines * 32, n / workers);
    ask_huge_table(&huge, OWN_BASE + LV_MEMO_AT, sizeof(Known) << LV_MEMO_BITS, n / workers);
    ask_huge(&huge, SUPS, SUPS_MAX);
    if (workers > 1 && n >= (1ull << 20)) {
        madvise((void *)(OWN_BASE + MEMO_AT), lines * 64, MADV_POPULATE_WRITE);
        if (WIDE) madvise((void *)(OWN_BASE + FACTS_AT), lines * sizeof(Facts), MADV_POPULATE_WRITE);
        else madvise((void *)(OWN_BASE + MEMO4_AT), short_lines * 32, MADV_POPULATE_WRITE);
    }
    pthread_once(&tables_once, fill_tables);
    hc2_clear();
    G.clears = 0;
    return (Hc2 *)&G;
}
#endif

#ifdef HC2_FAULTS
static int hc2_check_once(Hc2 *h, u32 decl, u32 max_order);
#include <stdio.h>
static u64 fault_tries, faults, refused;
__attribute__((destructor)) static void say_faults(void) { fprintf(stderr, "hc2: %lu faults in %lu tries, %lu declarations refused\n", faults, fault_tries, refused); }
int hc2_check(Hc2 *h, u32 decl, u32 max_order) {
    static _Thread_local u64 seed = 88172645463325252ull;
    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
    if (h && seed % HC2_FAULTS == 0) {
        __atomic_fetch_add(&fault_tries, 1, __ATOMIC_RELAXED);
        G.fewer = 512 + (seed >> 20) % (seed >> 50 & 1 ? 4096 : 65536) & ~15ull;
        int said = hc2_check_once(h, decl, max_order);
        G.fewer = 0;
        if (said == S_STACK) __atomic_fetch_add(&faults, 1, __ATOMIC_RELAXED);
        else if (!said != !hc2_check_once(h, decl, max_order)) abort();
    }
    int said = hc2_check_once(h, decl, max_order);
    if (said) __atomic_fetch_add(&refused, 1, __ATOMIC_RELAXED);
    return said;
}
static int hc2_check_once(Hc2 *h, u32 decl, u32 max_order) {
#else
int hc2_check(Hc2 *h, u32 decl, u32 max_order) {
#endif
    if (!h || decl >= G.env.ndecls) return S_KIND;
#ifdef HC2_THREADS
    /* What `safe` says holds if all before the declaration can be seen, and nothing else. */
    u32 sees = S.safe[decl] ? seen_by(decl, max_order) : NONE;
    if (sees == NONE) return S_VISIBLE;
    shared_enter();
    if (unlikely(G.epoch != S.epoch || G.full || G.max_order > max_order)) hc2_clear();
    G.max_order = max_order;
    G.visible = sees;
#else
    if (G.full || G.top > VALS_AT + VALS_KEEP || G.nvals * 4 > G.tab_mask * 3 || G.spine_top > SPINES_AT + SPINES_MAX / 4 * 3 || G.max_order > max_order) hc2_clear();
    if (G.max_order > max_order) G.visible = 0;
    G.max_order = max_order;
    while (G.visible < G.env.ndecls && G.env.decls[G.visible].order <= max_order) G.visible++;
    /* Every value has 32 bytes or more, so the table is never more than 7/8 full. */
    u64 end = G.top + 32 * (G.tab_mask / 8 * 7 - G.nvals);
    G.vals_end = end < VALS_AT + VALS_MAX - 4096 ? end : VALS_AT + VALS_MAX - 4096;
#endif
    G.err = 0;
    G.catch = 0;
#ifdef HC2_THREADS
    G.masking = 0; /* a fault may have left one there */
#endif
    IF_VERIFIED(verifying = 0;)
    G.trying = 0;
    G.scope = 0;
    /* The most that any declaration of Init or Mathlib is known to take is 567,117, but proofs by evaluation in smaller exports
       take 2.6 million, and src/ needs many times as long for these. It checks what takes more than this. */
    G.steps = 1 << 22;
    G.fsp = (u32 *)FRAMES + FRAME_WORDS - 1024;
    int ok = check_on_stack(decl);
#ifdef HC2_THREADS
    shared_leave();
#endif
    if (ok && !G.err) return 0;
    return G.err ? G.err : S_SHAPE;
}

/* For tests and measurements. */
u64 hc2_stat(u32 what) {
    switch (what) {
#ifdef HC2_THREADS
    case 0: return S.top - VALS_AT;
    case 1: return S.spine_top - SPINES_AT;
    case 2: return G.nvals; /* 0 without HC2_REPORT, see ONE_VALUE_MORE */
    case 3: return S.clears;
    case 9: return G.clears;
#else
    case 0: return G.top - VALS_AT;
    case 1: return G.spine_top - SPINES_AT;
    case 2: return G.nvals;
    case 3: return G.clears;
#endif
    case 4: return (G.tab_mask + 1) * 4;
#ifdef HC2_THREADS
    case 10: return (S.record_top - RECORD_ID(RECORDS_AT)) * 8;
#endif
    case 8: return G.max_order;
    }
#ifdef HC2_COUNT
    if (what >= 32 && what < 64) return G.count[what - 32];
#endif
    return 0;
}

/* The base of gs belongs to whoever calls: the copies that scripts/one_place.c is for have their nodes there, and
   it only sets the base once. So it is HC2_BASE only within leaner_hc2. Returns whether that was done. */
#ifndef HC2_FLAT
static int gs_quick; /* see gs_try */
static int gs_get(u64 *at) {
    if (gs_quick) { __asm__("rdgsbase %0" : "=r"(*at)); return 1; }
    return !syscall(SYS_arch_prctl, ARCH_GET_GS, at);
}
static int gs_set(u64 at) {
    if (gs_quick) { __asm__ volatile("wrgsbase %0" :: "r"(at) : "memory"); return 1; }
    return !syscall(SYS_arch_prctl, ARCH_SET_GS, at);
}
/* Whether the instructions are allowed (HWCAP2_FSGSBASE) and really move it, which Intel SDE does not notice. */
static int gs_try(void) {
    static const u64 probe[2] = {1, 2};
    u64 before;
    if (!(getauxval(AT_HWCAP2) >> 1 & 1) || syscall(SYS_arch_prctl, ARCH_GET_GS, &before)
        || syscall(SYS_arch_prctl, ARCH_SET_GS, probe)) return 0;
    __asm__ volatile("wrgsbase %0" :: "r"(probe + 1) : "memory");
    u64 seen = *(const volatile u64 GS *)0;
    __asm__ volatile("wrgsbase %0" :: "r"(probe) : "memory");
    if (syscall(SYS_arch_prctl, ARCH_SET_GS, before)) __builtin_trap();
    return seen == 2;
}
#endif

/* What src/hc2.blood calls with a Vec of words. The first says what to do. 0 is yes, but for HC2_BEGIN_WORKER,
   which gives an engine, and the two for a range, which give where they ended: see check_range. */
enum { HC2_BEGIN, HC2_CHECK, HC2_ASK, HC2_ASK_WORKERS, HC2_BEGIN_WORKER, HC2_CHECK_WORKER, HC2_END_WORKER, HC2_CHECK_RANGE, HC2_CHECK_RANGE_WORKER,
       HC2_STREAM_PREP, HC2_STREAM_BEGIN, HC2_STREAM_PUBLISH, HC2_STREAM_DONE, HC2_STREAM_WORK, HC2_STREAM_COLLECT };
#define ENV_WORDS 37
typedef struct { const u64 *at; u64 len, cap; } Words;
static Hc2 *begin(const Words *w, u32 workers) {
    const u64 *x = w->at;
    if (w->len != ENV_WORDS) return 0;
    Hc2Env e = {
        (const Expr *)x[1], x[2], (const u32 *)x[3], x[4], (const Level *)x[5], x[6], (const Decl *)x[7], x[8],
        (const u32 *)x[9], x[10], (const u32 *)x[11], x[12], (const Rule *)x[13], x[14],
        x[15], x[16], x[17], x[18], x[19], x[20], x[21], x[22], (const u32 *)x[23], x[24], (const u32 *)x[25], x[26],
        x[27], x[28], x[29], x[30], x[31], x[32], x[33], x[34], x[35], x[36],
    };
    return hc2_new(&e, workers);
}
/* HC2_CHECK_RANGE: checks declarations from the one in word 1 on, and says which is the first that it leaves: the one in word 2,
   one without D_ALONE, for which src/ has more to look at, or one it does not accept, with NOT_ACCEPTED.
   HC2_CHECK_RANGE_WORKER is the same for the engine of a worker. */
#define D_ALONE 32
#define NOT_ACCEPTED (1ull << 32)
static u64 check_range(u64 i, u64 end) {
    for (; i < end && i < G.env.ndecls; i++) {
        const Decl *d = &G.env.decls[i];
        if (!(d->flags & D_ALONE)) break;
        if (hc2_check((Hc2 *)&G, (u32)i, d->order - (d->kind != K_CTOR && d->kind != K_REC))) return i | NOT_ACCEPTED;
    }
    return i;
}
#ifndef HC2_THREADS
/* The same file compiled with HC2_THREADS, if that is linked in. */
__attribute__((weak)) u64 leaner_hc2_threads(const Words *w, u64 arg);
u64 leaner_hc2(const Words *w, u64 arg) {
    u64 what = w->at[0];
    if (unlikely(what >= HC2_ASK && what != HC2_CHECK_RANGE)) {
        if (what == HC2_ASK) return 0;
        if (what == HC2_ASK_WORKERS || !leaner_hc2_threads) return !leaner_hc2_threads;
        return leaner_hc2_threads(w, arg);
    }
#ifndef HC2_FLAT
    if (what == HC2_BEGIN) gs_quick = gs_try();
    u64 before;
    if (!gs_get(&before) || !gs_set(HC2_BASE)) return what == HC2_CHECK_RANGE ? w->at[1] : S_ROOM;
#endif
    u64 said = what == HC2_CHECK_RANGE ? check_range(w->at[1], w->at[2])
        : what == HC2_CHECK ? (u64)hc2_check((Hc2 *)&G, w->at[1], w->at[2]) : begin(w, 1) ? 0 : S_ROOM;
#ifndef HC2_FLAT
    if (!gs_set(before)) __builtin_trap(); /* the caller would read other tables */
#endif
    return said;
}
#else
#ifndef HC2_FLAT
static pthread_once_t gs_once = PTHREAD_ONCE_INIT;
static void gs_look(void) { gs_quick = gs_try(); }
static int enter(u64 *before) { return gs_get(before) && gs_set(HC2_BASE); }
static void leave(u64 before) { if (!gs_set(before)) __builtin_trap(); }
#else
static int enter(u64 *before) { *before = 0; return 1; }
static void leave(u64 before) { (void)before; }
#endif
#ifdef HC2_THREADS
/* ---- Streaming parse+check pipeline (HC2_STREAM_* opcodes). */
static void *fresh_noreserve(u64 bytes) {
    char *p = mmap(0, bytes + 64, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return 0;
    *(u64 *)p = bytes + 64;
    return p + 64;
}

static u64 stream_prep(void) {
    pthread_mutex_lock(&stream_mu);
    stream_state = 0;
    stream_done = 0;
    stream_waiters = 0;
    stream_workers_active = 0;
    pthread_mutex_unlock(&stream_mu);
    return 0;
}

/* words[1..27]: exprs, max_exprs, est_exprs, max_decls, max_levels, max_us, max_params, max_rules, max_names,
   nat, zero, succ, string, btrue, bfalse, quot_mk, modern, of_list, chr, chr_of, cons, nil, bytes_mk, byte, byte_of, array_mk, huge. */
static u64 stream_begin(const Words *w, u64 workers) {
    if (w->len != 28) return 1;
    const u64 *x = w->at;
    if (x[2] > (SIDE_MOST - 65536) / 4) return 1;
#ifdef HC2_EXPRS
    if (x[1] != HC2_EXPRS) return 1;
#endif
    pthread_mutex_lock(&shared_users);
    if (S.live) { pthread_mutex_unlock(&shared_users); return 1; }
    S.streaming = 1;
    S.st_max_exprs = x[2];
    S.st_est_exprs = x[3] ? x[3] : x[2];
    S.st_max_decls = x[4];
    S.st_max_levels = x[5];
    S.st_max_us = x[6];
    S.st_max_params = x[7];
    S.st_max_rules = x[8];
    S.st_max_names = x[9];
    S.st_big_offs_cap = 1ul << 20;
    S.st_big_data_cap = 1ul << 24;
    S.st_text_offs_cap = 1ul << 20;
    S.st_text_data_cap = 1ul << 24;
    S.st_deferred_cap = S.st_max_decls;
    S.st_decls = fresh_noreserve((S.st_max_decls + 1) * sizeof(Decl));
    S.st_levels = fresh_noreserve((S.st_max_levels + 1) * sizeof(Level));
    S.st_us = fresh_noreserve((S.st_max_us + 1) * 4);
    S.st_params = fresh_noreserve((S.st_max_params + 1) * 4);
    S.st_rules = fresh_noreserve((S.st_max_rules + 1) * sizeof(Rule));
    S.st_by_name = fresh_noreserve((S.st_max_names + 1) * 4);
    S.st_big_offs = fresh_noreserve(S.st_big_offs_cap * 4);
    S.st_big_data = fresh_noreserve(S.st_big_data_cap * 4);
    S.st_text_offs = fresh_noreserve(S.st_text_offs_cap * 4);
    S.st_text_data = fresh_noreserve(S.st_text_data_cap * 4);
    S.st_deferred = fresh_noreserve((S.st_deferred_cap + 1) * 4);
    if (!S.st_decls || !S.st_levels || !S.st_us || !S.st_params || !S.st_rules || !S.st_by_name
        || !S.st_big_offs || !S.st_big_data || !S.st_text_offs || !S.st_text_data || !S.st_deferred) {
        shared_free();
        pthread_mutex_unlock(&shared_users);
        return 1;
    }
    S.st_env = (Hc2Env){
        .exprs = (const Expr *)x[1], .nexprs = S.st_max_exprs,
        .us = S.st_us, .nus = S.st_max_us,
        .levels = S.st_levels, .nlevels = S.st_max_levels,
        .decls = S.st_decls, .ndecls = S.st_max_decls,
        .by_name = S.st_by_name, .nnames = S.st_max_names,
        .params = S.st_params, .nparams = S.st_max_params,
        .rules = S.st_rules, .nrules = S.st_max_rules,
        .nat = (u32)x[10], .zero = (u32)x[11], .succ = (u32)x[12], .string = (u32)x[13],
        .btrue = (u32)x[14], .bfalse = (u32)x[15], .quot_mk = (u32)x[16], .modern = (u32)x[17],
        .bigs = S.st_big_offs, .nbigs = 0,
        .texts = S.st_text_offs, .ntexts = 0,
        .of_list = (u32)x[18], .chr = (u32)x[19], .chr_of = (u32)x[20], .cons = (u32)x[21], .nil = (u32)x[22],
        .bytes_mk = (u32)x[23], .byte = (u32)x[24], .byte_of = (u32)x[25], .array_mk = (u32)x[26],
        .huge = x[27],
    };
    u64 before;
    int ok = 0;
#ifndef HC2_FLAT
    pthread_once(&gs_once, gs_look);
#endif
    if (enter(&before)) {
        ok = shared_new(&S.st_env, workers ? (u32)workers : 1);
        leave(before);
    }
    if (!ok) {
        shared_free();
        pthread_mutex_unlock(&shared_users);
        return 1;
    }
    S.users = 1; /* held by the stream until HC2_STREAM_COLLECT frees it */
    names_by_tag(&S.st_env, S.safe_by_tag);
    S.safe_top = S.safe_at = S.safe_named = S.safe_first = S.safe_some = S.safe_seen = 0;
    S.safe_bad = 0;
    pthread_mutex_unlock(&shared_users);
    pthread_mutex_lock(&stream_mu);
    stream_state = 1;
    pthread_cond_broadcast(&stream_cv);
    pthread_mutex_unlock(&stream_mu);
    return 0;
}

static u64 stream_name_of(const Hc2Env *env, const Expr *e, const u64 *by_tag) {
    if (e->tag != E_CONST && e->tag != E_PROJ) return by_tag[e->tag & 15];
    return (e->a < env->nnames ? __atomic_load_n(&env->by_name[e->a], __ATOMIC_RELAXED) : NONE) + 1ull;
}

static void shared_safe_inc(u64 prev_decls, u64 new_decls, u64 cur_exprs, u64 total_names, u64 total_rules) {
    if (S.safe_bad) return;
    const Expr *ex = S.st_env.exprs;
    u64 n = cur_exprs;
    const __m256i each = _mm256_setr_epi32(0, 8, 16, 24, 32, 40, 48, 56);
    u64 top = S.safe_top, cur = S.safe_at, named = S.safe_named, first = S.safe_first, some = S.safe_some, seen_i = S.safe_seen;
    int late = 0;
    Hc2Env tmp = S.st_env;
    tmp.nnames = total_names;
    for (u64 d = prev_decls; d < new_decls; d++) {
        const Decl *x = &S.st_decls[d];
        if (d && x[-1].order != x->order) first = d;
        int has_body = x->kind == K_DEF || x->kind == K_THM || x->kind == K_OPAQUE;
        u64 a = x->type, b = has_body ? x->value : a, last = a > b ? a : b;
        if (unlikely((a | b) % 4 || last / 4 >= n || (d && x->order < x[-1].order))) {
            for (u64 k = first; k < d; k++) S.safe[k] = 0;
            S.safe_bad = 1;
            return;
        }
        int bad_open = stream_info(&ex[a / 4]) != 0 || (ex[a / 4].flags & HAS_FVAR) != 0;
        if (has_body) bad_open |= stream_info(&ex[b / 4]) != 0 || (ex[b / 4].flags & HAS_FVAR) != 0;
        if (last / 4 >= top) top = last / 4 + 1;
        if (x->kind == K_REC) {
            if ((u64)x->rec.rules + x->rec.nrules > total_rules) {
                for (u64 k = first; k < d; k++) S.safe[k] = 0;
                S.safe_bad = 1;
                return;
            }
            for (u32 i = 0; i < x->rec.nrules; i++) {
                u64 r = S.st_rules[x->rec.rules + i].rhs;
                if (r % 4 || r / 4 >= n) {
                    for (u64 k = first; k < d; k++) S.safe[k] = 0;
                    S.safe_bad = 1;
                    return;
                }
                bad_open |= stream_info(&ex[r / 4]) != 0 || (ex[r / 4].flags & HAS_FVAR) != 0;
                if (r / 4 >= top) top = r / 4 + 1;
            }
        }
        if (unlikely(bad_open)) {
            for (u64 k = first; k < d; k++) S.safe[k] = 0;
            S.safe_bad = 1;
            return;
        }
#define INAMES(i) do { u64 c_ = stream_name_of(&tmp, &ex[i], S.safe_by_tag); if (c_ > named) named = c_; } while (0)
        for (; cur + 8 <= top; cur += 8) {
            __m256i w = _mm256_i32gather_epi32((const int *)&ex[cur].arg, each, 4);
            __m256i tag = _mm256_and_si256(_mm256_srli_epi32(w, 16), _mm256_set1_epi32(0xff));
            __m256i is = _mm256_or_si256(_mm256_cmpeq_epi32(tag, _mm256_set1_epi32(E_CONST)), _mm256_cmpgt_epi32(tag, _mm256_set1_epi32(E_NAT - 1)));
            for (u32 m = _mm256_movemask_ps(_mm256_castsi256_ps(is)); m; m &= m - 1) INAMES(cur + __builtin_ctz(m));
        }
        for (; cur < top; cur++) if (ex[cur].tag == E_CONST || ex[cur].tag >= E_NAT) INAMES(cur);
#undef INAMES
        if (x->kind == K_CTOR || x->kind == K_REC) late = 1;
        else if (likely(first)) S.safe[d] = named <= first;
        else {
            for (; seen_i < top; seen_i++) some |= stream_name_of(&tmp, &ex[seen_i], S.safe_by_tag);
            S.safe[d] = !some;
        }
        if (late && (d + 1 == new_decls || x[1].order != x->order)) {
            u8 safe = named <= d + 1;
            for (u64 k = first; k <= d; k++) if (S.st_decls[k].kind == K_CTOR || S.st_decls[k].kind == K_REC) S.safe[k] = safe;
            late = 0;
        }
    }
    S.safe_top = top; S.safe_at = cur; S.safe_named = named; S.safe_first = first; S.safe_some = some; S.safe_seen = seen_i;
}

static void stream_prefault_shared(void) {
    u32 total = S.st_pref_total;
    if (!total) return;
    for (;;) {
        if (unlikely(__atomic_load_n(&stream_done, __ATOMIC_RELAXED) == 2)) return;
        u32 k = __atomic_fetch_add(&S.st_pref_next, 1, __ATOMIC_RELAXED);
        if (k >= total) return;
        u64 rem = k;
        for (u32 i = 0; i < S.st_npref; i++) {
            if (rem < S.st_pref[i].chunks) {
                u64 off = rem * (16ul << 20);
                u64 len = S.st_pref[i].bytes - off;
                if (len > (16ul << 20)) len = 16ul << 20;
                madvise((void *)(S.st_pref[i].addr + off), len, MADV_POPULATE_WRITE);
                break;
            }
            rem -= S.st_pref[i].chunks;
        }
    }
}

/* words[1..20]: new_decls_ptr, new_decls_n, new_levels_ptr, new_levels_n, new_us_ptr, new_us_n,
   new_params_ptr, new_params_n, new_rules_ptr, new_rules_n, total_names,
   new_big_offs_ptr, new_big_offs_n, new_big_data_ptr, new_big_data_n,
   new_text_offs_ptr, new_text_offs_n, new_text_data_ptr, new_text_data_n, cur_exprs. */
static u64 stream_publish(const Words *w) {
    if (w->len != 21 || !S.live || !S.streaming) return 1;
    const u64 *x = w->at;
    u64 nd = x[2], nl = x[4], nu = x[6], np = x[8], nr = x[10], total_names = x[11];
    u64 nbo = x[13], nbd = x[15], nto = x[17], ntd = x[19], cur_exprs = x[20];
    if (S.raw_decls + nd > S.st_max_decls || S.raw_nlevels + nl > S.st_max_levels
        || S.raw_nus + nu > S.st_max_us || S.raw_nparams + np > S.st_max_params
        || S.raw_nrules + nr > S.st_max_rules || total_names > S.st_max_names
        || S.raw_nbigs + nbo > S.st_big_offs_cap || S.raw_big_data + nbd > S.st_big_data_cap
        || S.raw_ntexts + nto > S.st_text_offs_cap || S.raw_text_data + ntd > S.st_text_data_cap
        || cur_exprs > S.st_max_exprs || (S.raw_nlevels + nl) >> 31)
        return 1;
    if (nl) memcpy(S.st_levels + S.raw_nlevels, (const void *)x[3], nl * sizeof(Level));
    u64 next_nlevels = S.raw_nlevels + nl;
    if (nu) {
        const u32 *us_in = (const u32 *)x[5];
        u32 no = 0;
        for (u64 i = 0; i < nu; i++) no |= us_in[i] >= (u32)next_nlevels;
        if (no) return 1;
        memcpy(S.st_us + S.raw_nus, us_in, nu * 4);
    }
    if (np) {
        const u32 *p_in = (const u32 *)x[7];
        u32 high = 0;
        for (u64 i = 0; i < np; i++) high |= p_in[i];
        if (high >> 31) return 1;
        memcpy(S.st_params + S.raw_nparams, p_in, np * 4);
    }
    if (nr) memcpy(S.st_rules + S.raw_nrules, (const void *)x[9], nr * sizeof(Rule));
    if (total_names > S.raw_nnames) memset(S.st_by_name + S.raw_nnames, 0xff, (total_names - S.raw_nnames) * 4);
    if (nd) {
        memcpy(S.st_decls + S.raw_decls, (const void *)x[1], nd * sizeof(Decl));
        for (u64 i = 0; i < nd; i++) {
            u32 nm = S.st_decls[S.raw_decls + i].name;
            if (nm < total_names) __atomic_store_n(&S.st_by_name[nm], (u32)(S.raw_decls + i), __ATOMIC_RELAXED);
        }
    }
    if (nbd) memcpy(S.st_big_data + S.raw_big_data, (const void *)x[14], nbd * 4);
    if (nbo) {
        const u32 *offs = (const u32 *)x[12];
        for (u64 i = 0; i < nbo; i++) S.st_big_offs[S.raw_nbigs + i] = (u32)S.raw_big_data + offs[i];
    }
    if (ntd) memcpy(S.st_text_data + S.raw_text_data, (const void *)x[18], ntd * 4);
    if (nto) {
        const u32 *offs = (const u32 *)x[16];
        for (u64 i = 0; i < nto; i++) S.st_text_offs[S.raw_ntexts + i] = (u32)S.raw_text_data + offs[i];
    }
    pthread_mutex_lock(&stream_mu);
    S.raw_exprs = cur_exprs;
    S.raw_nlevels = next_nlevels;
    S.raw_nus += nu;
    S.raw_nparams += np;
    S.raw_nrules += nr;
    S.raw_nnames = total_names;
    S.raw_nbigs += nbo;
    S.raw_big_data += nbd;
    S.raw_ntexts += nto;
    S.raw_text_data += ntd;
    S.raw_decls += nd;
    if (stream_waiters) pthread_cond_broadcast(&stream_cv);
    pthread_mutex_unlock(&stream_mu);
    return 0;
}

static u64 stream_finish(u64 mode) {
    if (mode == 4) {
        pthread_mutex_lock(&shared_users);
        if (S.live && S.streaming && S.users && !--S.users) shared_free();
        pthread_mutex_unlock(&shared_users);
        return 0;
    }
    pthread_mutex_lock(&stream_mu);
    if (stream_state == 0) stream_state = 2;
    stream_done = (mode >= 2) ? 2u : 1u;
    pthread_cond_broadcast(&stream_cv);
    if (mode == 3) {
        while (stream_workers_active > 0) pthread_cond_wait(&stream_cv, &stream_mu);
    }
    pthread_mutex_unlock(&stream_mu);
    return 0;
}

static void stream_defer(u32 decl) {
    pthread_mutex_lock(&stream_mu);
    if (S.st_ndeferred < S.st_deferred_cap) S.st_deferred[S.st_ndeferred++] = decl;
    else stream_done = 2;
    pthread_mutex_unlock(&stream_mu);
}

/* words[1] = wid, words[2] = chunk_size, arg = total workers. */
static u64 stream_work(const Words *w, u64 workers) {
    if (w->len < 3) return 0;
    u64 wid = w->at[1], chunk = w->at[2] ? w->at[2] : 8192;
    pthread_mutex_lock(&stream_mu);
    while (stream_state == 0) pthread_cond_wait(&stream_cv, &stream_mu);
    if (stream_state == 2 || stream_done == 2 || (stream_done == 1 && S.st_next_decl >= S.raw_decls)) {
        pthread_mutex_unlock(&stream_mu);
        return 0;
    }
    stream_workers_active++;
    pthread_mutex_unlock(&stream_mu);

    stream_prefault_shared();

    pthread_mutex_lock(&stream_mu);
    if (stream_done == 2 || (stream_done == 1 && S.st_next_decl >= S.raw_decls)) {
        if (--stream_workers_active == 0) pthread_cond_broadcast(&stream_cv);
        pthread_mutex_unlock(&stream_mu);
        return 0;
    }
    pthread_mutex_unlock(&stream_mu);

    u64 before, accepted = 0;
    int started = 0;
    char *all = mmap(0, RESERVED, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (all != MAP_FAILED) {
        G.own = (u64)all - LOWEST;
        if (enter(&before)) {
            started = hc2_new(&S.st_env, workers ? (u32)workers : 1) != 0;
            leave(before);
        }
        if (!started) {
            munmap(all, RESERVED);
            memset(&G, 0, sizeof G);
        }
    }
    if (started && enter(&before)) {
        for (;;) {
            u64 lo = 0, hi = 0;
            pthread_mutex_lock(&stream_mu);
            for (;;) {
                if (stream_done == 2) break;
                if (S.st_next_decl < S.pub_decls) {
                    lo = S.st_next_decl;
                    hi = S.pub_decls - lo > chunk ? lo + chunk : S.pub_decls;
                    S.st_next_decl = hi;
                    G.env.nexprs = S.pub_exprs;
                    G.env.ndecls = S.pub_decls;
                    G.env.nlevels = S.pub_nlevels;
                    G.env.nus = S.pub_nus;
                    G.env.nparams = S.pub_nparams;
                    G.env.nrules = S.pub_nrules;
                    G.env.nnames = S.pub_nnames;
                    G.env.nbigs = S.pub_nbigs;
                    G.env.ntexts = S.pub_ntexts;
                    break;
                }
                if (S.pub_decls < S.raw_decls && !S.safe_busy) {
                    S.safe_busy = 1;
                    u64 prev = S.pub_decls, r_decls = S.raw_decls, r_exprs = S.raw_exprs;
                    u64 r_nlevels = S.raw_nlevels, r_nus = S.raw_nus, r_nparams = S.raw_nparams;
                    u64 r_nrules = S.raw_nrules, r_nnames = S.raw_nnames, r_nbigs = S.raw_nbigs, r_ntexts = S.raw_ntexts;
                    pthread_mutex_unlock(&stream_mu);
                    shared_safe_inc(prev, r_decls, r_exprs, r_nnames, r_nrules);
                    pthread_mutex_lock(&stream_mu);
                    S.pub_exprs = r_exprs;
                    S.pub_nlevels = r_nlevels;
                    S.pub_nus = r_nus;
                    S.pub_nparams = r_nparams;
                    S.pub_nrules = r_nrules;
                    S.pub_nnames = r_nnames;
                    S.pub_nbigs = r_nbigs;
                    S.pub_ntexts = r_ntexts;
                    S.pub_decls = r_decls;
                    S.safe_busy = 0;
                    pthread_cond_broadcast(&stream_cv);
                    continue;
                }
                if (stream_done && !S.safe_busy && S.pub_decls >= S.raw_decls) break;
                stream_waiters++;
                pthread_cond_wait(&stream_cv, &stream_mu);
                stream_waiters--;
            }
            pthread_mutex_unlock(&stream_mu);
            if (lo >= hi) break;
            for (u64 i = lo; i < hi; ) {
                if (unlikely(__atomic_load_n(&stream_done, __ATOMIC_RELAXED) == 2)) goto done_work;
                u64 at = check_range(i, hi);
                if (at >= NOT_ACCEPTED) at -= NOT_ACCEPTED;
                if (at > i) { accepted += at - i; i = at; }
                if (i < hi) {
                    stream_defer((u32)i);
                    i++;
                }
            }
        }
done_work:
        leave(before);
    }
    if (started) {
        if (wid < 1024) S.st_accepted[wid] = accepted;
#ifdef HC2_REPORT
        fprintf(stderr, "hc2: %lu MB values, %lu MB spines, %lu values of this worker, %lu clears of all and %lu of its own, %lu places, %lu MB of records for all\n", hc2_stat(0) >> 20, hc2_stat(1) >> 20,
                hc2_stat(2), hc2_stat(3), hc2_stat(9), hc2_stat(4) / 8, hc2_stat(10) >> 20);
#endif
#if defined(HC2_REPORT) && defined(HC2_COUNT)
        say_counts();
#endif
        u64 own = G.own;
        hc2_free();
        munmap((void *)(own + LOWEST), RESERVED);
    }
    pthread_mutex_lock(&stream_mu);
    if (--stream_workers_active == 0) pthread_cond_broadcast(&stream_cv);
    pthread_mutex_unlock(&stream_mu);
    return accepted;
}

static int cmp_u32(const void *a, const void *b) {
    u32 x = *(const u32 *)a, y = *(const u32 *)b;
    return (x > y) - (x < y);
}

/* words[1] = def_ptr (0 to query), words[2] = def_cap, words[3] = acc_ptr, words[4] = workers,
   words[5] = keep_if_eq (0 = always free shared; >0 = keep shared until exit only if pub == keep_if_eq).
   Returns checked watermark when words[1] != 0 (0 on early abort), or st_ndeferred when words[1] == 0. */
static u64 stream_collect(const Words *w) {
    if (w->len < 6) return 0;
    if (!S.live || !S.streaming) return 0;
    int aborted = stream_done == 2;
    if (w->at[1] == 0) return aborted ? 0 : S.st_ndeferred;
    u32 *def_out = (u32 *)w->at[1];
    u64 def_cap = w->at[2];
    u64 *acc_out = (u64 *)w->at[3];
    u64 workers = w->at[4];
    u64 keep_if_eq = w->at[5];
    u64 pub = 0;
    if (!aborted) {
        u64 ndef = S.st_ndeferred;
        if (ndef > 1) qsort(S.st_deferred, ndef, sizeof(u32), cmp_u32);
        if (ndef > def_cap) ndef = def_cap;
        if (ndef) memcpy(def_out, S.st_deferred, ndef * sizeof(u32));
        if (acc_out) {
            u64 nw = workers < 1024 ? workers : 1024;
            for (u64 i = 0; i < nw; i++) acc_out[i] = S.st_accepted[i];
        }
        pub = S.st_next_decl < S.pub_decls ? S.st_next_decl : S.pub_decls;
    }
    if (aborted || !keep_if_eq || pub != keep_if_eq) {
        pthread_mutex_lock(&shared_users);
        if (S.users && !--S.users) shared_free();
        pthread_mutex_unlock(&shared_users);
    }
    return pub;
}
#endif

/* HC2_BEGIN_WORKER gives a new engine to the thread that asks, or 0, with the number of workers in `arg`; the two
   others get what it gave there. An engine is the thread's that asked for it: another one is answered as if there
   was none. */
u64 leaner_hc2(const Words *w, u64 arg) {
    u64 what = w->at[0], before, said = S_ROOM;
    if (unlikely(what >= HC2_STREAM_PREP)) {
        if (what == HC2_STREAM_PREP) return stream_prep();
        if (what == HC2_STREAM_BEGIN) return stream_begin(w, arg);
        if (what == HC2_STREAM_PUBLISH) return stream_publish(w);
        if (what == HC2_STREAM_DONE) return stream_finish(arg);
        if (what == HC2_STREAM_WORK) return stream_work(w, arg);
        if (what == HC2_STREAM_COLLECT) return stream_collect(w);
        return 1;
    }
    if (what == HC2_BEGIN_WORKER) {
#ifndef HC2_FLAT
        pthread_once(&gs_once, gs_look);
#endif
        /* Whoever keeps one while the workers run has the same again as a worker. */
        if (G.live) { G.begun++; return (u64)&G; }
        char *all = mmap(0, RESERVED, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (all == MAP_FAILED) return 0;
        G.own = (u64)all - LOWEST;
        int ok = 0;
        if (enter(&before)) {
            ok = begin(w, arg ? arg : 1) != 0;
            leave(before);
        }
        if (ok) { G.begun = 1; return (u64)&G; }
        munmap(all, RESERVED);
        memset(&G, 0, sizeof G);
        return 0;
    }
    if (what == HC2_CHECK_RANGE_WORKER) {
        said = w->at[1];
        if (arg && arg == (u64)&G && G.live && enter(&before)) {
            said = check_range(w->at[1], w->at[2]);
            leave(before);
        }
        return said;
    }
    if (!arg || arg != (u64)&G || !G.live) return what == HC2_CHECK_WORKER ? S_ROOM : 0;
    if (what == HC2_CHECK_WORKER) {
        if (enter(&before)) {
            said = hc2_check((Hc2 *)&G, w->at[1], w->at[2]);
            leave(before);
        }
        return said;
    }
    if (--G.begun) return 0;
#ifdef HC2_REPORT
    fprintf(stderr, "hc2: %lu MB values, %lu MB spines, %lu values of this worker, %lu clears of all and %lu of its own, %lu places, %lu MB of records for all\n", hc2_stat(0) >> 20, hc2_stat(1) >> 20,
            hc2_stat(2), hc2_stat(3), hc2_stat(9), hc2_stat(4) / 8, hc2_stat(10) >> 20);
#endif
#if defined(HC2_REPORT) && defined(HC2_COUNT)
    say_counts();
#endif
    u64 own = G.own;
    hc2_free();
    munmap((void *)(own + LOWEST), RESERVED);
    return 0;
}
#endif
