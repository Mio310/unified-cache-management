#pragma once

#include <algorithm>
#include <memory>
#include <vector>

namespace UC::SPLI {

// Serial writer, immutable readers. Capture is O(1); a later append copies at
// most one 64-item chunk, never the complete history on the request path.
template <class T> class HistoryLog {
public:
    struct Chunk {
        std::shared_ptr<const Chunk> previous;
        std::vector<T> values;
    };
    using View = std::shared_ptr<const Chunk>;
    void Append(T value)
    {
        if (!tail_ || tail_->values.size() == 64) {
            tail_ = std::make_shared<Chunk>(Chunk{tail_, {}});
        } else if (!tail_.unique()) {
            tail_ = std::make_shared<Chunk>(*tail_);
        }
        tail_->values.push_back(std::move(value));
    }
    View Capture() const { return tail_; }
    static std::vector<T> Materialize(View view)
    {
        std::vector<const Chunk*> chunks;
        for (auto node = view; node; node = node->previous) { chunks.push_back(node.get()); }
        std::vector<T> result;
        for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) {
            result.insert(result.end(), (*it)->values.begin(), (*it)->values.end());
        }
        return result;
    }
private:
    std::shared_ptr<Chunk> tail_;
};
}  // namespace UC::SPLI
