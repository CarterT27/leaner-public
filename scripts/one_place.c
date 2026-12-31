/* Linked into the optimised build only, see use_one_place in build_optimized.py.

   With one thread there is one Hc, and it can be where the code expects it: the_hc below. The
   functions that check are there twice. Those that are made for this place are only called if
   the Hc is there and the expressions were set apart, which each call for a declaration looks up.

   Setting apart: the expressions move to the start of a range of addresses that has room for
   whatever a 32-bit id can ask for, of which nothing else is ever used. The address of an
   expression is 8 * id behind the first one (ID_STEP in src/types.blood), so that is 32 GiB. The
   copies have the start of the range as a constant, so it is the same in every run. An id that is
   too large is an address without memory then, and stops the program as the check of the id would
   have done.

   The nodes are at the start of such a range too, with the same step for their ids. They are there
   from when the Hc comes to its place until it is freed. They become more, so only a part of the
   range can be used, and nodes_apart of src/pages.blood asks for the next. What was not used yet in
   that part is zero, like the first node: a kind that does not exist, for which there is no type.

   Five tables that never change their size have places too, from when the Hc comes to its own. The
   copies have all of these addresses in their instructions: that of the nodes and of `many` as a
   distance from the base of the segment gs, which nothing else uses in a program for Linux, and
   the others as they are. So none of these may ever be somewhere else while a copy runs.
   leaner_ready looks at all of them before each declaration, and Hc.clear() keeps them where they
   are, see leaner_table. */

#define _GNU_SOURCE
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

/* Valgrind has no room for that much, so nothing is set apart there. For counting with it, and
   nothing else, a build can have less. With 0 it never happens, which is for training. */
#define ID_STEP 4 /* as in src/types.blood */
#ifndef RANGE
#define RANGE ((size_t)EXPR_BYTES / ID_STEP << 32)
#endif
#ifndef NODES_RANGE
#define NODES_RANGE (RANGE ? (size_t)NODE_BYTES / ID_STEP << 32 : 0)
#endif
#define STEP ((size_t)2 << 20) /* a huge page, 0x200000 */

/* Where the range of the expressions starts: low enough for an instruction to have the address in
   it, without a register, and above the program itself and where Linux begins its heap. It is taken
   before main. If it is not free, nothing is set apart. A heap that grows up to it goes on elsewhere,
   for which M_TRIM_THRESHOLD in src/pages.blood is needed. */
#define EXPRS_AT 0x70000000ul
__asm__(".globl leaner_exprs\n.set leaner_exprs, 0x70000010");
static char *exprs_range; /* 0 if it was not free, and once it is used */

/* Below that, places for the smaller tables: LOW_AT is where these are in an Hc and how large an
   entry is. Each place is a whole number of huge pages with room for the largest that
   Hc.for_workers makes, which is 2^24 entries of 16 bytes, and a block's header. */
#define LOW_BYTES (((size_t)256 << 20) + STEP)
#define LOWEST (EXPRS_AT - 4 * LOW_BYTES)
__asm__(".globl leaner_low0, leaner_low1, leaner_low2, leaner_low3\n"
        ".set leaner_low0, 0x70000010 - 4 * 0x10200000\n.set leaner_low1, 0x70000010 - 3 * 0x10200000\n"
        ".set leaner_low2, 0x70000010 - 2 * 0x10200000\n.set leaner_low3, 0x70000010 - 1 * 0x10200000");
static char *low_range;         /* 0 if that was not free, and while the tables are there */
static int low_wanted;          /* only with a range for the expressions: the copies need both */
static void take_low(void) {
    if (!low_wanted) return;    /* the addresses count towards a limit that somebody may have set */
    char *to = mmap((void *)LOWEST, 4 * LOW_BYTES, PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (to == (char *)LOWEST) low_range = to;
    else if (to != MAP_FAILED) munmap(to, 4 * LOW_BYTES);
}

/* As distances from the base of gs: `many` can have 2^31 bytes, which ends where the block of the
   nodes begins or before. A distance in an instruction is from -2^31 to 2^31 - 1. */
#define MANY_MOST ((size_t)1 << 31)
__asm__(".globl leaner_many, leaner_nodes_at\n.set leaner_many, -0x80000000\n.set leaner_nodes_at, 0x200000");

__attribute__((constructor)) static void take_range(void) {
    if (RANGE == 0) return;
    char *to = mmap((void *)EXPRS_AT, 4096 + RANGE, PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (to == (char *)EXPRS_AT) exprs_range = to;
    else if (to != MAP_FAILED) munmap(to, 4096 + RANGE); /* a kernel before 4.17 */
    low_wanted = exprs_range != 0;
    take_low();
}

struct vec { char *data; uint64_t len, cap; };

extern char the_hc[HC_BYTES];
char *the_exprs;          /* what was set apart, and how many there are */
uint64_t the_exprs_len;
static char *from;        /* where the Hc came from and will be freed */

/* The size of a block of glibc that is a mapping of its own, or 0. That has bit 1 set in its size,
   since some version without 16 bytes. free() unmaps that much from wherever the block is. */
static size_t mapping(char *data) {
    if ((uintptr_t)data % 4096 != 16) return 0;
    uint64_t size = *(uint64_t *)(data - 8);
    if ((size & 7) != 2 || *(uint64_t *)(data - 16)) return 0;
    size &= ~7ul;
    if (size % 4096 == 4080) size += 16;
    return size % 4096 ? 0 : size;
}

/* Different advice about huge pages splits a mapping, and mremap only takes one at a time. */
static int move(char *old, char *new, size_t bytes) {
    if (mremap(old, bytes, bytes, MREMAP_MAYMOVE | MREMAP_FIXED, new) != MAP_FAILED) return 1;
    if (bytes <= 4096) return 0;
    size_t half = bytes / 2 & ~4095ul;
    return move(old, new, half) && move(old + half, new + half, bytes - half);
}

static char *nodes;             /* where the block of the nodes starts, 0 without one */
static char *base;              /* of gs: STEP - 16 bytes before that */
static size_t nodes_size;       /* of the block that is there */
static size_t nodes_used;       /* so much of the range can be used */
static uint64_t nodes_cap;      /* the capacity when the block came */

static struct vec *nodes_of(char *hc) { return (struct vec *)(hc + NODES_AT); }

static void limit(size_t bytes) {
    if (bytes > NODES_RANGE) __builtin_trap();
    if (bytes > nodes_used && mprotect(nodes + nodes_used, bytes - nodes_used, PROT_READ | PROT_WRITE))
        __builtin_trap();
    if (bytes < nodes_used && mprotect(nodes + bytes, nodes_used - bytes, PROT_NONE)) __builtin_trap();
    nodes_used = bytes;
}

/* The tables: where they are in an Hc, how large an entry is, and where the block of each goes. */
static const struct { size_t at, bytes; } tables[] = {TABLES_AT}; /* `many` is the last */
#define TABLES (sizeof tables / sizeof *tables)
_Static_assert(TABLES == 5, "there are places for four tables and `many`");
static char *block[TABLES];
static size_t block_bytes[TABLES];
static struct vec *table_of(char *hc, int i) { return (struct vec *)(hc + tables[i].at); }

/* Moves all of them, or nothing. */
static int to_places(char *hc) {
    struct vec *v = nodes_of(hc);
    size_t size = mapping(v->data), range = NODES_RANGE + 4096, sizes[TABLES];
    if (size < STEP || size > NODES_RANGE || size < 16 + v->cap * NODE_BYTES || v->len > STEP / NODE_BYTES - 1)
        return 0;
    for (int i = 0; i < TABLES; i++) {
        struct vec *t = table_of(hc, i);
        size_t most = i == TABLES - 1 ? MANY_MOST : LOW_BYTES - 4096;
        sizes[i] = mapping(t->data);
        if (!sizes[i] || t->cap > most / tables[i].bytes || t->len > t->cap || sizes[i] < 16 + t->cap * tables[i].bytes
            || sizes[i] > most + 4096)
            return 0;
    }
    if (!low_range) take_low(); /* for an Hc after the first */
    if (!low_range) return 0;
    /* `many` at the start, then the nodes. */
    size_t before = MANY_MOST + STEP;
    char *at = mmap(0, before + range + STEP, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (at == MAP_FAILED) return 0;
    char *many = (char *)(((uintptr_t)at + STEP - 1) & ~(STEP - 1)), *to = many + before;
    if (many > at) munmap(at, many - at);
    munmap(to + range, at + STEP - many);
    for (int i = 0; i < TABLES; i++) {
        struct vec *t = table_of(hc, i);
        block[i] = i == TABLES - 1 ? many : low_range + i * LOW_BYTES;
        if (!move(t->data - 16, block[i], sizes[i])) __builtin_trap(); /* some of it may have moved */
        t->data = block[i] + 16;
        block_bytes[i] = sizes[i];
    }
    low_range = 0;
    if (!move(v->data - 16, to, size)) __builtin_trap();
    base = to - STEP + 16;
    nodes = to;
    nodes_size = nodes_used = size;
    nodes_cap = v->cap;
    limit(STEP);
    v->data = to + 16;
    v->cap = (STEP - 16) / NODE_BYTES;
    return 1;
}

/* For atoms_apart and the like in src/pages.blood: zeros, without another table. The block starts
   with its size. */
uint64_t leaner_table(struct vec *v) {
    if (!from) return 0;
    for (int i = 0; i < TABLES; i++) {
        if (v != table_of(the_hc, i)) continue;
        uint64_t size = *(uint64_t *)(block[i] + 8);
        if (v->data != block[i] + 16 || madvise(block[i], block_bytes[i], MADV_DONTNEED)) __builtin_trap();
        *(uint64_t *)(block[i] + 8) = size;
        return 1;
    }
    return 0;
}

/* Whether the copies may run, asked before each declaration: everything is where they expect it.
   The base of gs belongs to the thread. */
uint64_t leaner_ready(char *hc) {
    static __thread char *mine;
    if (hc != the_hc || !from || nodes_of(the_hc)->data != nodes + 16) return 0;
    for (int i = 0; i < TABLES; i++)
        if (table_of(the_hc, i)->data != block[i] + 16) return 0;
    if (mine != base) {
        if (syscall(SYS_arch_prctl, 0x1001 /* ARCH_SET_GS */, base)) return 0;
        mine = base;
    }
    return 1;
}

/* For nodes_apart of src/pages.blood. */
uint64_t leaner_nodes(struct vec *v, uint64_t again) {
    if (!nodes) return 0;
    if (v->data != nodes + 16) {
        if (v == nodes_of(the_hc)) __builtin_trap(); /* the copies would go on with the old ones */
        return 0;
    }
    if (again) {
        /* The block starts with its size. */
        uint64_t size = *(uint64_t *)(nodes + 8);
        if (madvise(nodes, nodes_used, MADV_DONTNEED)) __builtin_trap();
        *(uint64_t *)(nodes + 8) = size;
    }
    limit(again ? STEP : nodes_used + STEP);
    v->cap = (nodes_used - 16) / NODE_BYTES;
    return 1;
}

char *leaner_place(char *hc, uint64_t len) {
    if (from || len != 1) return hc;
    if (!to_places(hc)) return hc;
    memcpy(the_hc, hc, HC_BYTES);
    from = hc;
    return the_hc;
}

void leaner_take_back(struct vec *v) {
    if (v->data != the_hc) return;
    /* The block as it was, for free(), and nothing else of the range. */
    limit(nodes_size);
    munmap(nodes + nodes_size, NODES_RANGE + 4096 - nodes_size);
    /* The same for the tables, so that another Hc can come here once these are freed. */
    for (int i = 0; i < TABLES; i++) {
        size_t room = i == TABLES - 1 ? MANY_MOST + STEP : LOW_BYTES;
        if (room > block_bytes[i]) munmap(block[i] + block_bytes[i], room - block_bytes[i]);
    }
    nodes_of(the_hc)->len = 0;
    nodes_of(the_hc)->cap = nodes_cap;
    nodes = 0;
    memcpy(from, the_hc, HC_BYTES);
    v->data = from;
    from = 0;
}

void leaner_set_apart(struct vec *v) {
    char *data = v->data, *block = data - 16;
    uint64_t len = v->len;
    if (the_exprs && data == the_exprs) {
        if (len > the_exprs_len) return;
        size_t used = 16 + len * EXPR_BYTES, pages = (used + 4095) & ~4095ul;
        size_t prev_pages = (16 + the_exprs_len * EXPR_BYTES + 4095) & ~4095ul;
        memset(block + used, 0xff, pages - used);
        if (prev_pages > pages) {
            madvise(block + pages, prev_pages - pages, MADV_DONTNEED);
            mprotect(block + pages, prev_pages - pages, PROT_NONE);
        }
        the_exprs_len = len;
        return;
    }
    size_t size = mapping(data);
    if (!size || len > UINT32_MAX / ID_STEP) return;
    size_t used = 16 + len * EXPR_BYTES, pages = (used + 4095) & ~4095ul;
    if (v->cap < len || size < pages || size < 16 + v->cap * EXPR_BYTES) return;
    char *to = exprs_range;
    if (!to || size > 4096 + RANGE) return;
    exprs_range = 0;
    /* What follows in the last page is no expression: its kind and its parts are too large. As an
       id, all ones is 8 bytes before the end of what ids can reach, where no expression is. */
    memset(block + used, 0xff, pages - used);
    if (!move(block, to, pages)) __builtin_trap(); /* some of it may have moved */
    if (size > pages) munmap(block + pages, size - pages);
    v->data = the_exprs = to + 16;
    the_exprs_len = len;
}
