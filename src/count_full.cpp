// Weighted forward skip-grams, with article and anchor bounds from the official code.
#include <cstdint>
#include <cstddef>
using std::size_t;
#include <vector>

extern "C" uint64_t count_documents(const uint32_t* corpus, size_t length,
        const int32_t* lookup, int vocab, int window, uint64_t* forward) {
    std::vector<int32_t> doc;
    uint64_t anchors = 0;
    for (size_t i = 0; i < length; ++i) {
        if (corpus[i] != 0) {
            int token = lookup[corpus[i]];
            if (token >= 0) doc.push_back(token);
            continue;
        }
        const int end = static_cast<int>(doc.size()) - window - 1;
        for (int pos = 0; pos < end; ++pos) {
            auto* row = forward + static_cast<size_t>(doc[pos]) * vocab;
            for (int d = 1; d <= window; ++d) row[doc[pos+d]] += window+1-d;
        }
        if (end > 0) anchors += end;
        doc.clear();
    }
    return anchors;
}

