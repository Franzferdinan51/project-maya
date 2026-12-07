// src/mm3/mm3_kvstore.hpp - FlashKV stage 1: the SSD page store and the exact-LRU RAM pool over it.
//
// The design (docs/FLASHKV-DESIGN.md): a layer's KV cache lives on disk as fixed-size pages - page p of layer l at
// byte offset page_id(l, p) * page_bytes in one sparse file, so any page is one pread at a computed offset, with no
// index file to corrupt. RAM holds only a bounded pool of pages, exact-LRU across every layer (the MFlashKV cache
// planner's shape), and a worker thread prefetches pages the indexer is expected to select - previous-token and
// prefill selections - so decode does not stall on disk for a page that could have been predicted.
//
// KV pages are write-once: a position's K/V never changes after the forward that produced it. That is what makes
// this simple - a resident page is always identical to its disk copy, eviction never writes back, and store_page()
// (a new page being produced) is the only write path: through to disk, and into the pool if it lands there.
//
// Host code only, POSIX file I/O, no GPU: the same header serves the CUDA and Metal engines, and the tests run
// anywhere. Thread safety: the store's pread/pwrite are positional (no shared offset); the pool serialises its
// table on one mutex, and a page's bytes are stable while it is pinned by acquire().

#pragma once

#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mm3kv {

// A page's linear id from its layer and its page index within the layer.
inline uint64_t page_id(uint32_t layer, uint64_t page, uint64_t pages_per_layer) {
    return (uint64_t) layer * pages_per_layer + page;
}

// The disk half: one sparse file of fixed-size pages.
class PageStore {
public:
    // page_bytes must be a multiple of 4096 (the design's page alignment). Creates the file if absent.
    PageStore(std::string path, size_t page_bytes) : path_(std::move(path)), page_bytes_(page_bytes) {
        if (page_bytes_ % 4096 == 0 && page_bytes_ > 0)
            fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT, 0644);
    }
    ~PageStore() { if (fd_ >= 0) ::close(fd_); }
    PageStore(const PageStore&) = delete;
    PageStore& operator=(const PageStore&) = delete;

    bool ok() const { return fd_ >= 0; }
    size_t page_bytes() const { return page_bytes_; }
    const std::string& path() const { return path_; }

    // Reads one page. Bytes past the end of the file read as zero (a sparse page never written is an empty page,
    // not an error - a resumed session's unwritten tail is exactly that).
    bool read(uint64_t page, void* dst) const {
        if (fd_ < 0) return false;
        auto* out = (uint8_t*) dst;
        size_t done = 0;
        while (done < page_bytes_) {
            const ssize_t n = ::pread(fd_, out + done, page_bytes_ - done, (off_t) (page * page_bytes_ + done));
            if (n < 0) return false;
            if (n == 0) { std::memset(out + done, 0, page_bytes_ - done); return true; }
            done += (size_t) n;
        }
        return true;
    }

    bool write(uint64_t page, const void* src) {
        if (fd_ < 0) return false;
        const auto* in = (const uint8_t*) src;
        size_t done = 0;
        while (done < page_bytes_) {
            const ssize_t n = ::pwrite(fd_, in + done, page_bytes_ - done, (off_t) (page * page_bytes_ + done));
            if (n <= 0) return false;
            done += (size_t) n;
        }
        return true;
    }

    bool sync() { return fd_ >= 0 && ::fsync(fd_) == 0; }

private:
    std::string path_;
    size_t page_bytes_ = 0;
    int fd_ = -1;
};

// The RAM half: a bounded pool of pages over a PageStore, exact LRU, with a prefetch worker.
class PagePool {
public:
    struct Stats {
        uint64_t accesses = 0;       // acquire() calls
        uint64_t hits = 0;           // acquire() found the page resident
        uint64_t faults = 0;         // acquire() had to load it synchronously (the stall the design must minimise)
        uint64_t prefetches = 0;     // prefetch() requests accepted (not already resident or in flight)
        uint64_t prefetch_hits = 0;  // acquire() hits on pages a prefetch brought in
        uint64_t evictions = 0;
        uint64_t loads = 0;          // page loads from disk, fault and prefetch together
        uint64_t dropped = 0;        // prefetches dropped: no evictable slot when the load finished
    };

    PagePool(PageStore& store, size_t capacity_pages)
        : store_(store), capacity_(capacity_pages),
          arena_(capacity_pages * store.page_bytes()) {
        worker_ = std::thread([this] { run(); });
    }
    ~PagePool() {
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;

    size_t page_bytes() const { return store_.page_bytes(); }
    size_t capacity() const { return capacity_; }

    // The page's bytes, resident and pinned until release(). nullptr when the page cannot be loaded or every slot
    // is pinned. A miss loads synchronously and counts as a fault.
    const uint8_t* acquire(uint64_t page) {
        std::unique_lock<std::mutex> lk(mu_);
        ++stats_.accesses;
        auto it = table_.find(page);
        if (it != table_.end() && it->second.state == State::kResident) {
            ++stats_.hits;
            if (it->second.from_prefetch) { ++stats_.prefetch_hits; it->second.from_prefetch = false; }
            touch(it);
            ++it->second.pins;
            return slot_ptr(it->second.slot);
        }
        // Wait out an in-flight prefetch of the same page instead of loading it twice.
        if (it != table_.end() && it->second.state == State::kLoading) {
            cv_.wait(lk, [&] { return table_.count(page) == 0 || table_[page].state == State::kResident; });
            it = table_.find(page);
            if (it != table_.end() && it->second.state == State::kResident) {
                ++stats_.hits;
                touch(it);
                ++it->second.pins;
                return slot_ptr(it->second.slot);
            }
        }
        const int slot = take_slot(lk);
        if (slot < 0) return nullptr;
        Entry& e = table_[page];
        e.slot = slot;
        e.state = State::kLoading;
        lk.unlock();
        const bool ok_read = store_.read(page, slot_ptr(slot));
        lk.lock();
        auto cur = table_.find(page);
        if (cur == table_.end()) return nullptr;  // cannot happen: a loading entry is never evicted
        cur->second.state = State::kResident;
        cur->second.from_prefetch = false;
        cur->second.version = ++version_seq_;
        ++stats_.faults;
        ++stats_.loads;
        touch(cur);
        ++cur->second.pins;
        cv_.notify_all();
        return ok_read ? slot_ptr(slot) : nullptr;
    }

    void release(uint64_t page) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = table_.find(page);
        if (it != table_.end() && it->second.pins > 0) --it->second.pins;
    }

    // A newly produced page: written through to disk, and copied into the pool if a slot can be had without
    // evicting a pinned page (it is the most recent page of its layer - the next tokens are its likeliest readers).
    bool store_page(uint64_t page, const void* src) {
        if (!store_.write(page, src)) return false;
        std::unique_lock<std::mutex> lk(mu_);
        auto it = table_.find(page);
        if (it != table_.end() && it->second.state == State::kResident) {
            std::memcpy(slot_ptr(it->second.slot), src, page_bytes());
            it->second.version = ++version_seq_;
            touch(it);
            return true;
        }
        const int slot = take_slot(lk);
        if (slot < 0) return true;  // on disk is enough; the pool will fault it in if it is ever selected
        Entry& e = table_[page];
        e.slot = slot;
        e.state = State::kResident;
        e.from_prefetch = false;
        e.version = ++version_seq_;
        std::memcpy(slot_ptr(slot), src, page_bytes());
        touch(table_.find(page));
        return true;
    }

    // Ask the worker to bring a page in ahead of use. A no-op when the page is resident or already in flight.
    void prefetch(uint64_t page) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (table_.count(page) || inflight_.count(page)) return;
            inflight_.insert(page);
            queue_.push_back(page);
            ++stats_.prefetches;
        }
        cv_.notify_one();
    }

    // Waits until the prefetch queue has drained (tests, shutdown, a bench's warm-up boundary).
    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() && inflight_.empty(); });
    }

    bool resident(uint64_t page) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = table_.find(page);
        return it != table_.end() && it->second.state == State::kResident;
    }

    // Introspection for a second consumer of the arena (the engine's GPU-side pool tensors):
    // which slot holds a resident page, the version of its contents, and the slot's bytes.
    // A page's version changes whenever its bytes do, so a consumer can sync a slot only when
    // the version it last saw is stale. slot_data's pointer is valid while the page stays
    // resident; pin it with acquire() across any use that must not race an eviction.
    int slot_of(uint64_t page) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = table_.find(page);
        return it != table_.end() && it->second.state == State::kResident ? it->second.slot : -1;
    }
    uint64_t version_of(uint64_t page) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = table_.find(page);
        return it != table_.end() && it->second.state == State::kResident ? it->second.version : 0;
    }
    const uint8_t* slot_data(int slot) const {
        return arena_.data() + (size_t) slot * page_bytes();
    }

    Stats stats() {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    enum class State { kLoading, kResident };
    struct Entry {
        int slot = -1;
        int pins = 0;
        uint64_t version = 0;   // bumped on every content change (load, store_page)
        bool from_prefetch = false;
        State state = State::kLoading;
        std::list<uint64_t>::iterator lru_it;
        bool in_lru = false;
    };

    uint8_t* slot_ptr(int slot) { return arena_.data() + (size_t) slot * page_bytes(); }

    void touch(std::unordered_map<uint64_t, Entry>::iterator it) {
        if (it->second.in_lru) lru_.erase(it->second.lru_it);
        lru_.push_front(it->first);
        it->second.lru_it = lru_.begin();
        it->second.in_lru = true;
    }
    // A free slot, or the LRU tail's slot after evicting it. -1 when every slot is pinned or loading.
    // Call with mu_ held - eviction is pure bookkeeping and never drops the lock.
    int take_slot(std::unique_lock<std::mutex>&) {
        if ((int) used_slots_.size() < (int) capacity_) {
            for (size_t s = 0; s < capacity_; ++s)
                if (!used_slots_.count((int) s)) { used_slots_.insert((int) s); return (int) s; }
        }
        for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
            auto it = table_.find(*rit);
            if (it != table_.end() && it->second.state == State::kResident && it->second.pins == 0) {
                const int slot = it->second.slot;
                lru_.erase(it->second.lru_it);
                table_.erase(it);
                ++stats_.evictions;
                return slot;
            }
        }
        return -1;
    }

    void run() {
        std::vector<uint8_t> buf(page_bytes());
        for (;;) {
            uint64_t page;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                page = queue_.front();
                queue_.pop_front();
                Entry& e = table_[page];  // marks the page in flight; also the acquire() wait target
                e.state = State::kLoading;
            }
            const bool ok_read = store_.read(page, buf.data());
            {
                std::unique_lock<std::mutex> lk(mu_);
                inflight_.erase(page);
                auto it = table_.find(page);
                if (ok_read && it != table_.end() && it->second.state == State::kLoading) {
                    const int slot = take_slot(lk);
                    if (slot >= 0) {
                        auto cur = table_.find(page);
                        cur->second.slot = slot;
                        cur->second.state = State::kResident;
                        cur->second.from_prefetch = true;
                        cur->second.version = ++version_seq_;
                        std::memcpy(slot_ptr(slot), buf.data(), page_bytes());
                        touch(cur);
                        ++stats_.loads;
                    } else {
                        table_.erase(page);
                        ++stats_.dropped;
                    }
                } else if (it != table_.end() && it->second.state == State::kLoading) {
                    table_.erase(it);
                }
            }
            cv_.notify_all();
        }
    }

    PageStore& store_;
    size_t capacity_ = 0;
    std::vector<uint8_t> arena_;
    std::unordered_set<int> used_slots_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::unordered_map<uint64_t, Entry> table_;
    std::list<uint64_t> lru_;  // front: most recently used
    std::deque<uint64_t> queue_;
    std::unordered_set<uint64_t> inflight_;
    bool stop_ = false;
    std::thread worker_;
    Stats stats_;
    uint64_t version_seq_ = 0;
};

}  // namespace mm3kv
