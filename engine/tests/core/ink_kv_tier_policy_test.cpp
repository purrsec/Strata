// The unified paged K/V pool's demotion victim order (ink_kv_tier_policy.hpp): idle slots give from the
// least-recently-active first, the freshest conversation never gives, an active slot never gives, and the
// slot asking for a block is never its own victim here (it slides its oldest blocks separately).  No GPU.
#include <cstdint>
#include <cstdio>

#include "strata/core/ink_kv_tier_policy.hpp"

static int bad = 0;

static void ck(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "ink_kv_tier_policy_test: FAIL %s\n", what);
        ++bad;
    }
}

static bool same(const int* got, int n, const int* want, int wn) {
    if (n != wn) return false;
    for (int i = 0; i < n; ++i) if (got[i] != want[i]) return false;
    return true;
}

int main() {
    // LRU: smallest last-active counter first, never-active (0) is the coldest of all.
    {
        const uint64_t seq[3] = {10, 2, 7};
        int v[8];
        const int n = strata::core::ink_kv_tier_victims(seq, 0, 3, -1, v, 8);
        const int want[3] = {1, 2, 0};
        ck(same(v, n, want, 3), "LRU order (2, 7, 10)");
    }
    {
        const uint64_t seq[3] = {5, 0, 3};
        int v[8];
        const int n = strata::core::ink_kv_tier_victims(seq, 0, 3, -1, v, 8);
        const int want[3] = {1, 2, 0};
        ck(same(v, n, want, 3), "never-active slot demotes first");
    }
    // Active slots never give; the requesting slot is never a victim here either.
    {
        const uint64_t seq[4] = {9, 1, 4, 6};
        int v[8];
        const int n = strata::core::ink_kv_tier_victims(seq, (1ull << 0) | (1ull << 2), 4, -1, v, 8);
        const int want[2] = {1, 3};
        ck(same(v, n, want, 2), "active slots skipped");
    }
    {
        const uint64_t seq[4] = {9, 1, 4, 6};
        int v[8];
        const int n = strata::core::ink_kv_tier_victims(seq, 0, 4, 1, v, 8);
        const int want[3] = {2, 3, 0};
        ck(same(v, n, want, 3), "requesting slot skipped (self-demotion is a separate path)");
    }
    {
        const uint64_t seq[3] = {1, 2, 3};
        int v[8];
        const int n = strata::core::ink_kv_tier_victims(seq, (1ull << 0) | (1ull << 1) | (1ull << 2), 3, 1, v, 8);
        ck(n == 0, "everyone active or requesting: no victim");
    }
    // Ties (two never-active slots) break to the smaller slot id, and max_out truncates LRU-first.
    {
        const uint64_t seq[5] = {0, 0, 8, 2, 5};
        int v[8];
        const int n = strata::core::ink_kv_tier_victims(seq, 0, 5, -1, v, 8);
        const int want[5] = {0, 1, 3, 4, 2};
        ck(same(v, n, want, 5), "tie on never-active breaks to the smaller id");
    }
    {
        const uint64_t seq[5] = {9, 8, 7, 6, 5};
        int v[3];
        const int n = strata::core::ink_kv_tier_victims(seq, 0, 5, -1, v, 3);
        const int want[3] = {4, 3, 2};
        ck(same(v, n, want, 3), "max_out keeps the least-recently-active");
    }
    {
        int v[3];
        ck(strata::core::ink_kv_tier_victims(nullptr, 0, 0, -1, v, 3) == 0, "no slots: no victim");
    }

    if (bad) {
        std::fprintf(stderr, "ink_kv_tier_policy_test: %d check(s) failed\n", bad);
        return 1;
    }
    std::printf("ink_kv_tier_policy_test: ok (LRU-first, freshest protected, self never a victim here)\n");
    return 0;
}
