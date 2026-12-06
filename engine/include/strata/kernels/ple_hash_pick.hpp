// include/strata/kernels/ple_hash_pick.hpp - which n-gram hash goes with a PLE table (--ple-hash), and the host-only looks at a table.
//
// A table file holds rows, and its rows only mean something under the hash it was filled with: a table read under another hash gives rows that are in range and look like any others, of the wrong
// n-grams.  Nothing fails and nothing looks wrong.  So the hash follows the table:
//
//   --ple-hash auto      (default) the settings the table file carries itself (the GGUF keys <arch>.ple.layer_multipliers, .head_vocab_sizes, .head_offsets, which the published Qwen4 PLE GGUF
//                        carries), else the model's
//   --ple-hash model     the model's own, whatever the table file says
//   --ple-hash table     the table file's, and stop when it carries none
//   --ple-hash base=N[,seed=S][,vocab=V][,eos=E][,layer=L]
//                        the recipe both published models use (head sizes = the primes from N on, multipliers = a splitmix64 chain of the seed bounded by the token vocabulary) with these
//                        numbers; what is left out stays the model's.  Qwen4-35B-A3B is base=10000000, Qwen3.8-Flash-Next base=20000000, both seed 1234 and vocab 248320.
//   --ple-hash FILE.json any hash: {"layer_multipliers": [..], "head_vocab_sizes": [..], "head_offsets": [..], "eos_token_id": N (optional)}
//
// One implementation for every engine that reads a PLE table (the Strata engine in generate.cpp, strata-q4-lite): each gives its model's hash and its own row function, so a look shows the rows that
// engine reads.  The implementation is in src/kernels/ngram.cpp, beside the table reader.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::kernels {

/// An n-gram hash as plain numbers: token i reads, for each head h of its n-gram size, row `mixed % vocab[h] + offset[h]`, where `mixed` is the XOR of the last tokens times `mult`.
struct PleHashArrays {
    std::vector<uint64_t> mult;      ///< one per n-gram position
    std::vector<uint64_t> vocab;     ///< rows of each head
    std::vector<uint64_t> offset;    ///< first row of each head
    int32_t eos = 248044;            ///< the token that cuts the context
    uint64_t reach() const;          ///< the last row any head can ask for, plus one
    bool same(const PleHashArrays& o) const { return eos == o.eos && mult == o.mult && vocab == o.vocab && offset == o.offset; }
};

/// What the model says about its own hash.
struct PleHashModel {
    PleHashArrays arrays;
    int ngram = 3, heads_per = 8;
    int64_t vocab_base = 0;          ///< the recipe's numbers where the model states them; 0 / -1 where it states only the arrays (a GGUF model)
    int64_t seed = -1;
    int64_t token_vocab = 0;         ///< the recipe bounds the multipliers by it
    int divisible_by = 512;          ///< published tables round their row count up to a multiple of this
    bool eos_fixed = false;          ///< the engine's context cut is compiled in: eos= is refused
    std::string words;               ///< "the model's own (vocab base 10000000, seed 1234)"
};

struct PleHashPick {
    PleHashArrays hash;
    bool chosen = false;             ///< --ple-hash named it, or the table file carries it: nobody guessed
    std::string how;                 ///< where it came from, for one start line
};

/// The recipe: head sizes = the primes from `vocab_base` on (PLE layer index `layer` starts at the (layer * heads + 1)-th), offsets = their running sum; multipliers = 2 * (splitmix64(seed + 10007 *
/// layer + gamma * (i + 1)) % half_bound) + 1 with half_bound = (2^63 - 1) / token_vocab / 2.  The same numbers as strata::q4lite::PleHash::init.
void ple_recipe_sizes(int n_heads, int64_t vocab_base, int layer, std::vector<uint64_t>& vocab, std::vector<uint64_t>& offset);
void ple_recipe_mult(int ngram, int64_t seed, int64_t token_vocab, int layer, std::vector<uint64_t>& mult);

/// The hash arrays a GGUF file carries in its own metadata (any architecture prefix).  1 = found (`prefix` = the keys' common start, "qwen4exp.ple."), 0 = it carries none, -1 = unreadable (`err`).
int ple_hash_from_gguf(const std::string& path, PleHashArrays& out, std::string& prefix, std::string& err);

/// The hash of a run.  `spec` = --ple-hash ("" = auto), `table_path` = the --ple-gguf file ("" = none).  False with `err` only for a --ple-hash that cannot be followed, or a hash that reaches past
/// the reader's 32-bit row numbers.
bool ple_hash_pick(const std::string& spec, const std::string& table_path, const PleHashModel& model, PleHashPick& out, std::string& err);

/// One plain sentence on how a table's row count sits against the hash.  Never a refusal: the reader answers a row past the end with zeros.  When nobody chose the hash and the row count is the one
/// another vocab base gives, it says so - that is the silent wrong read.
std::string ple_fit_words(const PleHashPick& pick, const PleHashModel& model, uint64_t table_rows);

/// The engine's own row function under the picked hash: rows [n][heads] for tokens tok[0..n).  `ctx` = the (ngram - 1) tokens before tok[0], oldest first; null = the start of a sequence.
using PleRowsFn = std::function<void(const int32_t* tok, int n, const int32_t* ctx, uint32_t* out)>;

/// The host-only looks: nothing here starts a GPU.
struct PleDebugAsk {
    bool info = false;               ///< --ple-info: the hash in use and the table's facts side by side
    bool rows = false;               ///< --ple-rows: the rows each token reads, checked against a one-token-at-a-time pass; with a table also the gathered vector's norm and first values
    std::string dump;                ///< --ple-dump FILE: the gathered rows as float32 [tokens][heads * row width]
    std::string compare;             ///< --ple-compare OTHER.gguf: the table against another one at the same rows
    std::string table;               ///< --ple-gguf ("" = none)
    std::string why_no_table;        ///< "--no-ple" or "no --ple-gguf"
    std::vector<int32_t> ids;
    bool any() const { return info || rows || !dump.empty() || !compare.empty(); }
};
/// Returns the process exit code (0 done, 1 a file could not be read or a check failed, 2 the request cannot be followed).
int ple_debug(const PleDebugAsk& ask, const PleHashModel& model, const PleHashPick& pick, const PleRowsFn& rows_fn);

}  // namespace strata::kernels
