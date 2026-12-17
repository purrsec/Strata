// Inkling-2-Mini (strata-inkling CUDA): the unified paged K/V pool's tiering victim order - VRAM holds the FRESHEST.
//
// The pool is one shared set of VRAM blocks; host RAM slabs are the cold tier.  When a block is needed and the
// pool is empty, blocks move VRAM -> host (lossless, page-table rewrite), and the question is WHO gives.
// The first rule demoted the idle slot holding the MOST VRAM blocks, whole-slot: that is precisely backwards -
// the just-parked conversation is both the richest and the freshest, so a working session was pushed to host
// RAM the moment it took a breath between turns, and a solo turn ran with a stale active-mask and demoted
// ITSELF while generating (the pool then read back over PCIe behind the FreeKV filter: reasoning loops past
// ~30K and a ~50 tok/s ceiling where a fresh single stream does 200+).
//
// The rule now: idle slots give, from the least-recently-active first (`seq`, 0 = never active - long-parked
// conversations go cold before anything working does); an active slot never gives; the slot asking for the
// block never gives here (it slides its OWN oldest blocks to host separately, as the far past of a session
// that outgrows the pool); on resume the freshest blocks come back hot (the promotion walks the newest first).
#pragma once

#include <cstdint>

namespace strata::core {

// Demotion victim order: every idle slot (not in `active_mask`, not `requesting_slot`) from the smallest
// `seq` (the least recently active) to the largest, ties broken by the smaller slot id.  `seq` is the
// per-slot last-active counter of the pool (0 = never active = the coldest).  Returns how many victims
// were written to `out` (at most `max_out`); the caller demotes from the victims' oldest blocks first,
// only as many blocks as it needs.
inline int ink_kv_tier_victims(const uint64_t* seq, uint64_t active_mask, int n_slots, int requesting_slot,
                               int* out, int max_out) {
    int n = 0;
    for (;;) {
        int best = -1;
        for (int s = 0; s < n_slots; ++s) {
            if (s == requesting_slot || (active_mask & (1ull << s))) continue;
            bool taken = false;
            for (int i = 0; i < n; ++i) if (out[i] == s) { taken = true; break; }
            if (taken) continue;
            if (best < 0 || seq[s] < seq[best]) best = s;
        }
        if (best < 0 || n >= max_out) break;
        out[n++] = best;
    }
    return n;
}

}  // namespace strata::core
