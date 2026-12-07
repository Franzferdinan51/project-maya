// tests/mm3_kvstore_test.cpp - mm3_kvstore.hpp's page store and LRU pool (no model, no GPU).
//
// What FlashKV stage 1 must prove before any engine wiring (docs/FLASHKV-DESIGN.md):
//   * the store: a page written is the page read back, at any offset; a page never written reads as zeros
//     (a resumed session's sparse tail); overwriting a page replaces it whole;
//   * the pool: exact LRU eviction order across pages; a pinned page is never evicted, and a pool whose every
//     slot is pinned refuses a new page instead of evicting one in use;
//   * prefetch: a prefetched page is acquired as a hit with no fault, and concurrent acquires of one missing
//     page load it exactly once;
//   * store_page writes through: an evicted page re-acquired returns the bytes that were stored, from disk.
//
// With a trace file argument (step,layer,page per line, CSV) the binary instead replays the trace through a
// pool of the given page capacity and prints the fault rate - the stage-1 hit-rate gate's harness, fed by real
// indexer selections once the engine dumps them (stage 2) and by hand until then:
//   mm3_kvstore_test <trace.csv> <pool_pages>
#include "../src/mm3/mm3_kvstore.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr size_t kPage = 4096;

std::vector<uint8_t> pattern(uint8_t seed) {
    std::vector<uint8_t> v(kPage);
    for (size_t i = 0; i < kPage; ++i) v[i] = (uint8_t) (seed + i * 7);
    return v;
}

bool bytes_eq(const uint8_t* a, const std::vector<uint8_t>& b) {
    return a && std::memcmp(a, b.data(), kPage) == 0;
}

int replay(const char* trace_path, size_t pool_pages) {
    std::ifstream in(trace_path);
    if (!in) { std::printf("cannot open trace %s\n", trace_path); return 2; }
    const std::string store_path = std::string(trace_path) + ".kvstore";
    std::filesystem::remove(store_path);
    mm3kv::PageStore store(store_path, kPage);
    if (!store.ok()) { std::printf("cannot open store\n"); return 2; }
    mm3kv::PagePool pool(store, pool_pages);
    std::string line;
    uint64_t prev_step = UINT64_MAX;
    std::vector<uint64_t> prev_pages;
    uint64_t steps = 0;
    while (std::getline(in, line)) {
        unsigned long long step, layer, page;
        if (std::sscanf(line.c_str(), "%llu,%llu,%llu", &step, &layer, &page) != 3) continue;
        const uint64_t id = (uint64_t) layer * 1000000 + page;
        if (step != prev_step) {
            // The predictor under test: last step's selections are this step's prefetches.
            for (uint64_t p : prev_pages) pool.prefetch(p);
            pool.drain();
            prev_pages.clear();
            prev_step = step;
            ++steps;
        }
        const uint8_t* b = pool.acquire(id);
        if (b) pool.release(id);
        prev_pages.push_back(id);
    }
    const auto st = pool.stats();
    std::printf("trace replay: %llu steps, %llu accesses, %llu hits, %llu faults, fault rate %.2f%%\n",
                (unsigned long long) steps, (unsigned long long) st.accesses,
                (unsigned long long) st.hits, (unsigned long long) st.faults,
                st.accesses ? 100.0 * (double) st.faults / (double) st.accesses : 0.0);
    std::filesystem::remove(store_path);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3) return replay(argv[1], (size_t) std::stoull(argv[2]));

    const std::string path = (std::filesystem::temp_directory_path() / "mm3_kvstore_test.bin").string();
    std::filesystem::remove(path);

    std::printf("page store\n");
    {
        mm3kv::PageStore store(path, kPage);
        check(store.ok(), "store opens");
        const auto p3 = pattern(3), p9 = pattern(9);
        check(store.write(3, p3.data()), "write page 3");
        check(store.write(9, p9.data()), "write page 9 (sparse gap before it)");
        std::vector<uint8_t> out(kPage, 0xFF);
        check(store.read(3, out.data()) && out == p3, "page 3 reads back");
        check(store.read(9, out.data()) && out == p9, "page 9 reads back");
        check(store.read(5, out.data()) && out == std::vector<uint8_t>(kPage, 0),
              "never-written page 5 reads as zeros");
        const auto p3b = pattern(33);
        check(store.write(3, p3b.data()) && store.read(3, out.data()) && out == p3b,
              "overwriting page 3 replaces it whole");
    }

    std::printf("pool: LRU, pins, write-through\n");
    {
        mm3kv::PageStore store(path, kPage);
        mm3kv::PagePool pool(store, 3);
        const auto a = pattern(1), b = pattern(2), c = pattern(3), d = pattern(4);
        check(pool.store_page(10, a.data()) && pool.store_page(11, b.data()) && pool.store_page(12, c.data()),
              "store_page fills the pool");
        check(bytes_eq(pool.acquire(10), a), "page 10 acquired (now most-recent)");
        pool.release(10);
        check(pool.store_page(13, d.data()), "store_page of a 4th page evicts the LRU page (11)");
        check(!pool.resident(11) && pool.resident(10) && pool.resident(12) && pool.resident(13),
              "eviction took 11, kept 10/12/13");
        check(bytes_eq(pool.acquire(11), b), "evicted page 11 re-acquired with its bytes, from disk");
        pool.release(11);
        check(pool.stats().faults == 1, "exactly one fault so far (the re-acquire of 11)");

        const uint8_t* p10 = pool.acquire(10);
        const uint8_t* p12 = pool.acquire(12);
        const uint8_t* p13 = pool.acquire(13);
        check(p10 && p12 && p13, "three pages pinned at once");
        check(pool.acquire(99) == nullptr, "all slots pinned: a new page is refused, none evicted");
        pool.release(10);
        pool.release(12);
        pool.release(13);
    }

    std::printf("pool: prefetch and single-load\n");
    {
        mm3kv::PageStore store(path, kPage);
        const auto z = pattern(77);
        store.write(42, z.data());
        mm3kv::PagePool pool(store, 4);
        pool.prefetch(42);
        pool.drain();
        check(pool.resident(42), "prefetch brought page 42 in");
        check(bytes_eq(pool.acquire(42), z), "prefetched page acquires as a hit with its bytes");
        pool.release(42);
        const auto st = pool.stats();
        check(st.faults == 0 && st.prefetch_hits == 1, "no fault, one prefetch hit");

        std::vector<std::thread> ts;
        std::vector<const uint8_t*> got(8, nullptr);
        for (int i = 0; i < 8; ++i)
            ts.emplace_back([&, i] { got[i] = pool.acquire(43); if (got[i]) pool.release(43); });
        for (auto& t : ts) t.join();
        bool all = true;
        for (const uint8_t* g : got) all = all && g != nullptr;
        check(all, "8 concurrent acquires of one missing page all succeed");
        check(pool.stats().loads == 2, "the missing page loaded exactly once (plus the prefetch load)");
    }

    std::filesystem::remove(path);
    std::printf(g_fail ? "FAILURES: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
