// The FreeKV Top-K host-block selector (ink_host_kv_attn.cpp) must pin, on top of the scored Top-K:
//   - the 2 earliest host blocks (attention sinks / system header), and
//   - the `recent_n` most recent host blocks PER ACTIVE SLOT (slot_mask), so a conversation whose K/V was
//     demoted to host RAM keeps its own recent turns exactly attended (the loop bug: the model re-did
//     finished work because the demoted recent context sat behind the similarity filter).
// Pinned blocks must not consume the scored `top_k`, the returned count must never exceed `cap`
// (the TideCache tile buffer is kTideTileBlks blocks), and up to `cap` candidates everything is exact.
// No GPU: the selector is host AVX2 code (x86-64 only; other builds register a stated skip).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ink_host_kv_attn.hpp"

using strata::ink::InkBlockSummary;
using strata::ink::InkHostKvUniqueBlock;

namespace {

constexpr int kBlockTok = 256;
constexpr int kRows     = 256 * 8 * 128;      // one FP16 block: 256 tokens x 8 KV heads x 128 dims

int failures = 0;

void ck(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "ink_spec_kv_topk_test: FAIL %s\n", what);
        ++failures;
    }
}

bool selected(const std::vector<int>& out, int idx) {
    for (int o : out) if (o == idx) return true;
    return false;
}

// One fake slab holding 2 physical blocks (all zero: scores tie, so what the test checks is the pin set).
struct FakeSlab {
    std::vector<uint16_t> k;                 // FP16 path
    std::vector<uint8_t>  kbf;               // BF16C path (192 B/head rows)
    std::vector<float>    ksc;               // BF16C per-head e_max scales
    std::vector<InkBlockSummary> sums;      // 2 lazily built summaries
    const void* raw_k = nullptr;
    const float* raw_ksc = nullptr;
    InkBlockSummary* sums_ptr = nullptr;

    FakeSlab() : k((size_t)2 * kRows, 0), kbf((size_t)2 * 256 * 8 * 192, 0), ksc((size_t)2 * 256 * 8, 0.0f), sums(2) {
        raw_k = k.data();
        raw_ksc = ksc.data();
        sums_ptr = sums.data();
    }
};

// Build n candidate blocks: block i covers [owner_lo[i], owner_hi[i]] of the active-slot masks.
// mask_for: which of the M slots attend candidate i (bitmask); every block uses physical boff = i % 2.
std::vector<InkHostKvUniqueBlock> make_blocks(int n, const std::vector<uint32_t>& masks) {
    std::vector<InkHostKvUniqueBlock> ub(n);
    for (int i = 0; i < n; ++i) {
        ub[i].slab = 0;
        ub[i].boff = i % 2;
        ub[i].pos_start = i * kBlockTok;
        ub[i].max_pos_len = kBlockTok;
        ub[i].slot_mask = masks[(size_t)i];
    }
    return ub;
}

std::vector<float> make_q(int M) { return std::vector<float>((size_t)M * 24 * 128, 0.25f); }

// The newest candidate of every active slot must be in the selection, and the count must be <= cap.
void check_common(const char* name, const std::vector<int>& out, const std::vector<InkHostKvUniqueBlock>& ub,
                  int M, int cap, int expect_at_least) {
    ck((int)out.size() <= cap, "cap never exceeded (tile buffer)");
    ck((int)out.size() >= expect_at_least, "pinned blocks all returned");
    for (int i = 1; i < (int)out.size(); ++i) ck(out[i - 1] < out[i], "selection sorted by block order");
    for (int m = 0; m < M; ++m) {
        int newest = -1;
        for (int i = 0; i < (int)ub.size(); ++i)
            if (ub[i].slot_mask & (1u << m)) newest = std::max(newest, i);
        ck(newest < 0 || selected(out, newest), "each active slot keeps its newest block");
    }
    (void)name;
}

}  // namespace

int main() {
    const int cap = 48, top = 32, recent = 16;

    // 1. Solo session, 100 host blocks: 2 sinks + 16 newest pinned, scored top fills the tile to 48.
    {
        std::vector<int> out(cap + 8);
        FakeSlab slab;
        const void* rks[1] = {slab.raw_k};
        InkBlockSummary* sss[1] = {slab.sums_ptr};
        auto ub = make_blocks(100, std::vector<uint32_t>(100, 1u));
        const int n = strata::ink::ink_host_kv_select_topk_fp16(
            make_q(1).data(), rks, sss, ub.data(), 100, 1, top, cap, recent, out.data());
        ck(n == 48, "solo 100 blocks: sinks 2 + recent 16 + scored 30 = cap");
        out.resize((size_t)n);
        ck(selected(out, 0) && selected(out, 1), "solo: sink blocks pinned");
        for (int i = 84; i < 100; ++i) ck(selected(out, i), "solo: 16 newest blocks pinned");
        check_common("solo", out, ub, 1, cap, 18);
    }

    // 2. Two concurrent sessions (A: blocks 0..59, B: 40..99, 40..59 shared): BOTH keep their own recents.
    {
        std::vector<int> out(cap + 8);
        FakeSlab slab;
        const void* rks[1] = {slab.raw_k};
        InkBlockSummary* sss[1] = {slab.sums_ptr};
        std::vector<uint32_t> masks(100, 0u);
        for (int i = 0; i < 60; ++i) masks[i] |= 1u;
        for (int i = 40; i < 100; ++i) masks[i] |= 2u;
        auto ub = make_blocks(100, masks);
        const int n = strata::ink::ink_host_kv_select_topk_fp16(
            make_q(2).data(), rks, sss, ub.data(), 100, 2, top, cap, recent, out.data());
        out.resize((size_t)n);
        ck(n == 48, "two slots: pins 2 + 16 + 16 shared-aware, scored fills to cap");
        for (int i = 44; i < 60; ++i) ck(selected(out, i), "slot A keeps its 16 newest");
        for (int i = 84; i < 100; ++i) ck(selected(out, i), "slot B keeps its 16 newest");
        check_common("two slots", out, ub, 2, cap, 30);
    }

    // 3. 45 candidates fit the tile exactly: everything attended, no filter at all.
    {
        std::vector<int> out(cap + 8);
        FakeSlab slab;
        const void* rks[1] = {slab.raw_k};
        InkBlockSummary* sss[1] = {slab.sums_ptr};
        auto ub = make_blocks(45, std::vector<uint32_t>(45, 1u));
        const int n = strata::ink::ink_host_kv_select_topk_fp16(
            make_q(1).data(), rks, sss, ub.data(), 45, 1, top, cap, recent, out.data());
        ck(n == 45, "45 blocks <= cap: all returned");
        out.resize((size_t)n);
        check_common("exact regime", out, ub, 1, cap, 45);
    }

    // 4. STRATA_INK_SPEC_KV_RECENT=0 opts out of the recent pin: only the 2 sinks stay pinned for free.
    {
        std::vector<int> out(cap + 8);
        FakeSlab slab;
        const void* rks[1] = {slab.raw_k};
        InkBlockSummary* sss[1] = {slab.sums_ptr};
        auto ub = make_blocks(100, std::vector<uint32_t>(100, 1u));
        const int n = strata::ink::ink_host_kv_select_topk_fp16(
            make_q(1).data(), rks, sss, ub.data(), 100, 1, top, cap, 0, out.data());
        ck(n == 34, "recent=0: sinks 2 + scored top_k 32");
        out.resize((size_t)n);
        ck(selected(out, 0) && selected(out, 1), "recent=0: sinks still pinned");
        check_common("recent off", out, ub, 1, cap, 2);
    }

    // 5. Eight concurrent sessions x 12 blocks: the pin budget shrinks per slot (4 each) but never to zero,
    //    and the scored far past keeps a floor of room (cap - pins).
    {
        std::vector<int> out(cap + 8);
        FakeSlab slab;
        const void* rks[1] = {slab.raw_k};
        InkBlockSummary* sss[1] = {slab.sums_ptr};
        std::vector<uint32_t> masks(96, 0u);
        for (int s = 0; s < 8; ++s)
            for (int i = 0; i < 12; ++i) masks[(size_t)(s * 12 + i)] = 1u << s;
        auto ub = make_blocks(96, masks);
        const int n = strata::ink::ink_host_kv_select_topk_fp16(
            make_q(8).data(), rks, sss, ub.data(), 96, 8, top, cap, recent, out.data());
        out.resize((size_t)n);
        for (int s = 0; s < 8; ++s)
            for (int r = 0; r < 4; ++r) ck(selected(out, s * 12 + 11 - r), "8 slots: 4 newest each pinned");
        check_common("8 slots", out, ub, 8, cap, 34);
    }

    // 6. BF16C wrapper delegates to the same pin rules (the prod KV format).
    {
        std::vector<int> out(cap + 8);
        FakeSlab slab;
        const void* rks[1] = {slab.kbf.data()};
        const float* rksc[1] = {slab.raw_ksc};
        InkBlockSummary* sss[1] = {slab.sums_ptr};
        auto ub = make_blocks(100, std::vector<uint32_t>(100, 1u));
        const int n = strata::ink::ink_host_kv_select_topk_bf16c(
            make_q(1).data(), rks, rksc, sss, ub.data(), 100, 1, top, cap, recent, out.data());
        ck(n == 48, "bf16c: same tile fill as fp16");
        out.resize((size_t)n);
        for (int i = 84; i < 100; ++i) ck(selected(out, i), "bf16c: 16 newest pinned");
        check_common("bf16c", out, ub, 1, cap, 18);
    }

    // 7. 600 candidates (parallel scoring path): pins survive the threaded scorer, count stays <= cap.
    {
        std::vector<int> out(cap + 8);
        FakeSlab slab;
        const void* rks[1] = {slab.raw_k};
        InkBlockSummary* sss[1] = {slab.sums_ptr};
        auto ub = make_blocks(600, std::vector<uint32_t>(600, 1u));
        const int n = strata::ink::ink_host_kv_select_topk_fp16(
            make_q(1).data(), rks, sss, ub.data(), 600, 1, top, cap, recent, out.data());
        ck(n == cap, "600 blocks: still exactly cap blocks");
        out.resize((size_t)n);
        for (int i = 584; i < 600; ++i) ck(selected(out, i), "600 blocks: 16 newest pinned");
        check_common("parallel", out, ub, 1, cap, 18);
    }

    if (failures) {
        std::fprintf(stderr, "ink_spec_kv_topk_test: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("ink_spec_kv_topk_test: ok (sinks + per-slot recent pins + cap bounds)\n");
    return 0;
}
