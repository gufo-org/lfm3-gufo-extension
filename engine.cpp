#include "engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <gufo/ext/experimental/dflash2_drafter.hpp>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "continuation_hooks.hpp"
#include "hip/ops.hpp"
#include "hip/verify_ops.hpp"
#include "npu/d1.hpp"
#include "npu/engine.hpp"
#include "upload.hpp"
namespace gufo::models::lfm3 {
namespace {
void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
struct Buffer {
  void* data{};
  Buffer() = default;
  explicit Buffer(std::size_t bytes) {
    if (bytes)
      Check(hipMalloc(&data, bytes));
  }
  ~Buffer() {
    if (data)
      (void)hipFree(data);
  }
  Buffer(Buffer&& b) noexcept : data(std::exchange(b.data, nullptr)) {}
  Buffer& operator=(Buffer&& b) noexcept {
    std::swap(data, b.data);
    return *this;
  }
  Buffer(const Buffer&) = delete;
  float* floats() const { return static_cast<float*>(data); }
  gpu::Half* halves() const { return static_cast<gpu::Half*>(data); }
};
struct Stream {
  hipStream_t value{};
  Stream() { Check(hipStreamCreateWithFlags(&value, hipStreamNonBlocking)); }
  ~Stream() {
    if (value)
      (void)hipStreamDestroy(value);
  }
};
// Per-layer recurrent state: convolution history or the K/V cache.
struct State {
  Buffer conv, k, v;
  std::uint32_t capacity{};
};
std::vector<State> AllocateStates(const Config& c, std::uint32_t ctx) {
  std::vector<State> states;
  states.reserve(c.layers.size());
  for (std::size_t i = 0; i < c.layers.size(); ++i) {
    State s;
    if (c.layers[i] == LayerType::kConvolution) {
      // A new session's convolution history is empty (hipMalloc does not
      // clear memory, and the first prompt rows read it).
      const auto bytes = std::size_t(c.hidden) * (c.conv_width - 1) * 4;
      s.conv = Buffer(bytes);
      Check(hipMemset(s.conv.data, 0, bytes));
    } else {
      s.capacity = c.layers[i] == LayerType::kSlidingAttention
                       ? std::min(ctx, c.window)
                       : ctx;
      s.k = Buffer(std::size_t(s.capacity) * c.kv_heads[i] * c.head_dim * 2);
      s.v = Buffer(std::size_t(s.capacity) * c.kv_heads[i] * c.head_dim * 2);
    }
    states.push_back(std::move(s));
  }
  return states;
}
template<class F>
void Visit(Weights& w, F f) {
  f(w.embedding);
  f(w.output);
  f(w.output_norm);
  f(w.rope_freqs);
  for (auto& l : w.layers)
    for (auto* t :
         {&l.norm, &l.ffn_norm, &l.post_norm, &l.post_ffn_norm, &l.gate, &l.up,
          &l.down, &l.conv, &l.in_proj, &l.out_proj, &l.q, &l.k, &l.v,
          &l.q_norm, &l.k_norm, &l.attn_gate, &l.attn_out})
      if (t->data)
        f(*t);
}
}  // namespace
struct Model::Impl {
  std::unique_ptr<core::GgufReader> reader;
  std::unique_ptr<npu::Engine> npu;
  std::unique_ptr<npu::Decider> decider;  // d1 on the NPU
  std::unique_ptr<Tokenizer> tokenizer;
  Weights weights;
  DeviceWeights device;
  // States allocated during loading for the first session of this context.
  std::mutex prepared_mutex;
  std::uint32_t prepared_context{};
  std::vector<State> prepared;
  // DFlash2 drafter (AttachDrafter): its scratch serves one call at a time.
  std::unique_ptr<speculative::Dflash2Drafter> drafter;
  std::mutex draft_mutex;
  // The drafter's features, in order: the residual stream after these layers.
  std::vector<std::size_t> feature_after;
  std::vector<State> TakeStates(std::uint32_t ctx) {
    {
      std::lock_guard lock(prepared_mutex);
      if (ctx == prepared_context && !prepared.empty()) {
        prepared_context = 0;
        return std::exchange(prepared, {});
      }
    }
    return AllocateStates(weights.config, ctx);
  }
};
Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;
std::shared_ptr<Model> Model::Load(const std::string& path, std::string* error,
                                   std::uint32_t session_context,
                                   const std::string& npu_bundle) {
  try {
    auto m = std::shared_ptr<Model>(new Model);
    m->impl_->reader = core::GgufReader::OpenFile(path, error);
    if (!m->impl_->reader)
      return nullptr;
    auto w = Weights::Bind(*m->impl_->reader, error);
    if (!w)
      return nullptr;
    m->impl_->weights = *w;
    if (!npu_bundle.empty()) {
      const auto& c = m->impl_->weights.config;
      m->impl_->tokenizer = Tokenizer::Load(*m->impl_->reader, error);
      if (!m->impl_->tokenizer)
        return nullptr;
      if (c.decision) {
        m->impl_->decider = std::make_unique<npu::Decider>(m->impl_->weights);
        return m;
      }
      m->impl_->npu = npu::Engine::Open(m->impl_->weights, c.context, error);
      if (!m->impl_->npu)
        return nullptr;
      return m;
    }
    // Copy packed weights verbatim so quantization and mapped-file lifetime
    // never depend on a session; tied embeddings share one copy. The
    // tokenizer parses on this thread meanwhile.
    auto& device = m->impl_->device;
    Visit(m->impl_->weights, [&](Tensor& t) { device.Add(t); });
    auto upload = std::async(std::launch::async,
                             [&] { device.Upload(*m->impl_->reader); });
    m->impl_->tokenizer = Tokenizer::Load(*m->impl_->reader, error);
    // The driver maps the first session's caches while the disk is busy.
    const auto& c = m->impl_->weights.config;
    if (session_context == kModelContext)
      session_context = c.context;
    if (m->impl_->tokenizer && session_context &&
        session_context <= c.context) {
      m->impl_->prepared = AllocateStates(c, session_context);
      m->impl_->prepared_context = session_context;
    }
    upload.get();
    if (!m->impl_->tokenizer)
      return nullptr;
    Visit(m->impl_->weights, [&](Tensor& t) { device.Resolve(t); });
    return m;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}
const Config& Model::config() const {
  return impl_->weights.config;
}
const Tokenizer& Model::tokenizer() const {
  return *impl_->tokenizer;
}
bool Model::OnNpu() const {
  return impl_->npu != nullptr || impl_->decider != nullptr;
}
bool Model::AttachDrafter(const std::string& path, std::string* error) {
  try {
    if (OnNpu() || impl_->weights.config.decision)
      throw std::invalid_argument("LFM3 drafting needs a GPU text model");
    const auto& w = impl_->weights;
    if (w.embedding.type != core::GgmlType::kQ8_0 ||
        w.output.type != core::GgmlType::kQ8_0)
      throw std::invalid_argument(
          "LFM3 drafting needs the Q8_0 token embedding and head");
    speculative::Dflash2Drafter::Target target{.token_embd = w.embedding.data,
                                               .token_embd_norm = nullptr,
                                               .output = w.output.data,
                                               .vocab = int(w.config.vocab)};
    auto drafter = speculative::Dflash2Drafter::Open(path, target, error);
    if (!drafter)
      return false;
    if (drafter->hidden() != int(w.config.hidden) ||
        drafter->max_draft() + 1 > gpu::kVerifyRows)
      throw std::invalid_argument("DFlash2 draft " + path +
                                  ": not an LFM3 drafter");
    // target_layers are layer inputs: feature f is the residual after layer
    // target_layers[f] - 1.
    std::vector<std::size_t> after;
    for (const auto layer : drafter->target_layers()) {
      if (layer == 0 || layer > w.config.layers.size() ||
          (!after.empty() && layer - 1 <= after.back()))
        throw std::invalid_argument("DFlash2 draft " + path +
                                    ": unsupported target layers");
      after.push_back(layer - 1);
    }
    impl_->feature_after = std::move(after);
    impl_->drafter = std::move(drafter);
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
bool Model::HasDrafter() const {
  return impl_->drafter != nullptr;
}
namespace {
// Pinned drafter rows: the LFM3 drafter attends to every position and needs
// the sequence's start, which a ring smaller than the context would drop.
constexpr std::size_t kDraftSink = 256, kDraftRing = 8192;
}  // namespace
std::size_t Model::DraftPinnedRows(std::uint32_t context) const {
  // a ring that holds the whole context needs no pinned rows
  return impl_->drafter && context > kDraftRing ? kDraftSink : 0;
}
int Model::DraftLayers() const {
  return speculative::Dflash2Drafter::kLayers;
}
std::size_t Model::DraftRowBytes() const {
  return impl_->drafter
             ? std::size_t(impl_->drafter->kv_width()) * sizeof(gpu::Half)
             : 0;
}
std::size_t Model::MaxDraft() const {
  return impl_->drafter ? std::size_t(impl_->drafter->max_draft()) : 0;
}
static_assert(Session::kMaxVerifyRows == gpu::kVerifyRows);
struct Session::Impl {
  static constexpr std::size_t kChunk = Session::kPrefillChunk;
  std::shared_ptr<Model> model;
  Stream stream;
  std::uint32_t context, position{};
  bool poisoned{}, logits_ready{};
  Buffer ids, x, z, out, p, q, k, v, gate, a, ff_gate, ff_up, logits, frontier,
      inputs, decision_groups;
  std::vector<State> states;
  Buffer quantized, row_max, split_partial, split_tickets, attention_scratch,
      frequencies, chunk_k, chunk_v;
  // Decision readout scratch, grown on demand and reused across prompts.
  Buffer decision_indices, decision_hidden, decision_projected,
      decision_selected;
  std::size_t rows, decision_group_bytes{}, decision_capacity[4]{};
  // Drafting state (the model has a drafter): the drafter's context rings,
  // the features of the rows a pass runs, and a verification's rows: each
  // convolution layer's in_proj rows (to keep the history of the accepted
  // ones), the sliding rings' slots it overwrites, and its logits.
  struct Draft {
    // Context positions a drafter ring keeps: the drafter attends to the
    // last kContext injected positions and, past them, to the pinned rows of
    // the sequence's first Model::DraftPinnedRows positions.
    static constexpr std::size_t kContext = 8192;
    // Fewest injected positions a proposal reads: after a restore the
    // context starts empty, and proposals from a few rows rarely pay for
    // their verification.
    static constexpr std::size_t kMinContext = 32;
    speculative::Dflash2Drafter::State st;
    std::vector<Buffer> rings;  // K, V per drafter layer
    std::size_t cap{};
    Buffer feats, verify_p, ring_saved, verify_logits;
    std::vector<std::size_t> conv_slot;  // layer -> verify_p slot
    // Features of one-token decode steps not yet in the drafter's context
    // (positions [st.valid, st.valid + deferred_rows)): while a request
    // decodes plainly they wait here, and the next proposal, verification or
    // multi-row pass injects them in one call.
    static constexpr std::size_t kDeferRows = 64;  // 2.5 MiB
    Buffer deferred;
    std::size_t deferred_rows{};
    gpu::RingSlots swa{};
    std::uint32_t swa_capacity{};
    std::size_t verify_rows{};
  };
  std::unique_ptr<Draft> draft;
  Impl(std::shared_ptr<Model> m, std::uint32_t ctx, std::size_t rows = kChunk)
      : model(std::move(m)),
        context(ctx),
        rows(rows),
        ids(rows * sizeof(std::uint32_t)),
        x(rows * model->config().hidden * 4),
        z(rows * model->config().hidden * 4),
        out(rows * model->config().hidden * 4),
        p(rows * 3 * model->config().hidden * 4),
        q(rows * model->config().heads * model->config().head_dim * 4),
        k(rows * model->config().heads * model->config().head_dim * 4),
        v(rows * model->config().heads * model->config().head_dim * 4),
        gate(rows * model->config().heads * 4),
        a(rows * model->config().heads * model->config().head_dim * 4),
        ff_gate(rows * model->config().intermediate * 4),
        ff_up(rows * model->config().intermediate * 4),
        logits(kMaxBatch * model->config().vocab * 4),
        frontier(model->config().hidden * 4),
        inputs(kMaxBatch * model->config().hidden * 4) {
    const auto& c = model->config();
    const auto width =
        std::max({c.hidden * 3, c.intermediate, c.heads * c.head_dim});
    quantized = Buffer(gpu::DenseWorkspaceBytes(rows, width));
    row_max = Buffer(rows * sizeof(unsigned));
    split_partial = Buffer(gpu::SplitPartialBytes());
    split_tickets = Buffer(gpu::kMaxSplitUnits * sizeof(unsigned));
    Check(hipMemsetAsync(split_tickets.data, 0,
                         gpu::kMaxSplitUnits * sizeof(unsigned), stream.value));
    attention_scratch =
        Buffer(gpu::AttentionScratchBytes(c.heads, c.head_dim, ctx, rows));
    // Global then sliding-window RoPE frequencies.
    frequencies = Buffer(std::size_t(c.head_dim) * 4);
    chunk_k = Buffer(rows * c.heads * c.head_dim * sizeof(gpu::Half));
    chunk_v = Buffer(rows * c.heads * c.head_dim * sizeof(gpu::Half));
    gpu::RopeFrequencies(frequencies.floats(), c.head_dim, c.theta,
                         stream.value);
    gpu::RopeFrequencies(frequencies.floats() + c.head_dim / 2, c.head_dim,
                         c.theta_swa, stream.value);
    Check(hipStreamSynchronize(stream.value));

    states = model->impl_->TakeStates(ctx);
    if (model->impl_->drafter && !c.decision)
      AllocateDraft();
  }
  void AllocateDraft() {
    const auto& c = model->config();
    const auto& dr = *model->impl_->drafter;
    draft = std::make_unique<Draft>();
    auto& d = *draft;
    d.st.sink = model->DraftPinnedRows(context);
    d.cap = std::min<std::size_t>(context, Draft::kContext + d.st.sink);
    const auto ring = d.cap * std::size_t(dr.kv_width()) * sizeof(gpu::Half);
    for (int l = 0; l < speculative::Dflash2Drafter::kLayers; ++l) {
      d.rings.emplace_back(ring);
      d.rings.emplace_back(ring);
      d.st.k[l] = d.rings[2 * l].data;
      d.st.v[l] = d.rings[2 * l + 1].data;
      d.st.cap[l] = d.cap;
    }
    d.feats = Buffer(rows * dr.feature_floats() * 4);
    d.deferred = Buffer(Draft::kDeferRows * dr.feature_floats() * 4);
    std::size_t convs = 0, swas = 0;
    d.conv_slot.assign(c.layers.size(), 0);
    for (std::size_t i = 0; i < c.layers.size(); ++i)
      if (c.layers[i] == LayerType::kConvolution)
        d.conv_slot[i] = convs++;
      else if (c.layers[i] == LayerType::kSlidingAttention)
        ++swas;
    d.verify_p = Buffer(convs * gpu::kVerifyRows * 3 * c.hidden * 4);
    d.verify_logits = Buffer(std::size_t(gpu::kVerifyRows) * c.vocab * 4);
    if (2 * swas > std::size_t(gpu::RingSlots::kMax))
      throw std::runtime_error("LFM3 drafting: too many sliding layers");
    std::size_t saved = 0;
    for (std::size_t i = 0; i < c.layers.size(); ++i)
      if (c.layers[i] == LayerType::kSlidingAttention)
        saved += 2 * std::size_t(c.kv_heads[i]) * c.head_dim;
    d.ring_saved = Buffer(saved * gpu::kVerifyRows * sizeof(gpu::Half));
    std::size_t offset = 0;
    for (std::size_t i = 0; i < c.layers.size(); ++i) {
      if (c.layers[i] != LayerType::kSlidingAttention)
        continue;
      const int stride = int(c.kv_heads[i] * c.head_dim);
      if (d.swa.count && states[i].capacity != d.swa_capacity)
        throw std::runtime_error("LFM3 drafting: unequal sliding rings");
      d.swa_capacity = states[i].capacity;
      for (gpu::Half* ring : {states[i].k.halves(), states[i].v.halves()}) {
        d.swa.ring[d.swa.count] = ring;
        d.swa.saved[d.swa.count] = d.ring_saved.halves() + offset;
        d.swa.stride[d.swa.count++] = stride;
        offset += std::size_t(stride) * gpu::kVerifyRows;
      }
    }
  }
  // Injects n rows of features from position pos0 into the drafter's
  // context, which keeps the last Draft::kContext positions.
  void InjectDraft(const float* feats, std::size_t pos0, std::size_t n) {
    auto& d = *draft;
    std::lock_guard lock(model->impl_->draft_mutex);
    model->impl_->drafter->Inject(stream.value, d.st, feats, pos0, int(n));
    Check(hipStreamSynchronize(stream.value));
    if (d.st.valid - d.st.first > d.cap - d.st.sink)
      d.st.first = d.st.valid - (d.cap - d.st.sink);
  }
  // The deferred one-token features into the drafter's context.
  void FlushDraft() {
    if (!draft || !draft->deferred_rows)
      return;
    const auto rows = draft->deferred_rows;
    draft->deferred_rows = 0;
    InjectDraft(draft->deferred.floats(), draft->st.valid, rows);
  }
  // The pass's features into each session's drafter context, before the
  // positions advance. A lone one-token step defers its row (FlushDraft).
  void InjectFeatures(std::size_t n, std::span<Impl* const> batch) {
    if (batch.empty() && n == 1 && draft->deferred_rows < Draft::kDeferRows &&
        draft->st.valid + draft->deferred_rows == position) {
      const auto floats = model->impl_->drafter->feature_floats();
      Check(hipMemcpyAsync(
          draft->deferred.floats() + draft->deferred_rows * floats,
          draft->feats.floats(), floats * 4, hipMemcpyDeviceToDevice,
          stream.value));
      ++draft->deferred_rows;
      return;
    }
    FlushDraft();
    if (batch.empty()) {
      InjectDraft(draft->feats.floats(), position, n);
      return;
    }
    auto& dr = *model->impl_->drafter;
    const auto floats = dr.feature_floats();
    std::vector<speculative::Dflash2Drafter::Rows> rows;
    std::lock_guard lock(model->impl_->draft_mutex);
    const auto flush = [&] {
      if (rows.empty())
        return;
      dr.InjectRows(stream.value, rows);
      rows.clear();
    };
    for (std::size_t r = 0; r < batch.size(); ++r) {
      auto& owner = *batch[r];
      if (!owner.draft)
        continue;
      rows.push_back({.st = &owner.draft->st,
                      .feats = draft->feats.floats() + r * floats,
                      .pos0 = owner.position,
                      .n = 1});
      if (int(rows.size()) == dr.max_sessions())
        flush();
    }
    flush();
    Check(hipStreamSynchronize(stream.value));
    for (auto* owner : batch)
      if (owner->draft) {
        auto& st = owner->draft->st;
        if (st.valid - st.first > owner->draft->cap - st.sink)
          st.first = st.valid - (owner->draft->cap - st.sink);
      }
  }
  float* VerifyProjection(std::size_t layer) const {
    return draft->verify_p.floats() + draft->conv_slot[layer] *
                                          gpu::kVerifyRows * 3 *
                                          model->config().hidden;
  }
  // A pending verification's overwritten sliding slots back (no commit).
  void AbandonVerify() {
    if (!draft || draft->verify_rows == 0)
      return;
    gpu::CopyRingSlots(draft->swa, int(position), 0, int(draft->verify_rows),
                       int(draft->swa_capacity), true, stream.value);
    Check(hipStreamSynchronize(stream.value));
    draft->verify_rows = 0;
  }
  // The drafter's context restarts at position (a restore or reset).
  void RestartDraft() {
    if (!draft)
      return;
    draft->st.first = draft->st.valid = position;
    draft->deferred_rows = 0;
    draft->st.sink_valid = 0;  // FinishRestore sets the pinned rows it loads
    draft->st.f_pos = position ? position - 1 : std::size_t(-1);
    draft->verify_rows = 0;
  }
  void EnsureLogits() {
    if (logits_ready)
      return;
    gpu::Dense(model->impl_->weights.output, frontier.floats(), logits.floats(),
               1, stream.value);
    Check(hipGetLastError());
    Check(hipStreamSynchronize(stream.value));
    logits_ready = true;
  }
  // An independent d1 prompt of a decision pass: rows from begin, with its
  // own empty state and positions from zero. Masked prompts read their
  // groups (packed sets); the others are one bidirectional prompt.
  struct Segment {
    std::size_t begin, rows;
    bool masked;
  };
  // Rows of embeddings replace the token lookup when embeddings is set; it
  // holds n * hidden floats on the host, or on the device when on_device.
  // Decision passes list their prompts in segments (none: a single prompt,
  // masked by groups when given); they never update recurrent state.
  void Run(std::span<const std::uint32_t> tokens, bool output_logits,
           std::span<Impl* const> batch = {}, const float* embeddings = nullptr,
           std::size_t embedding_rows = 0, bool on_device = false,
           std::span<const std::int32_t> groups = {},
           std::span<const Segment> segments = {}, bool verify = false) {
    const auto& w = model->impl_->weights;
    const auto& c = w.config;
    const auto s = stream.value;
    const auto n = embeddings ? embedding_rows : tokens.size();
    const Segment whole{0, n, !groups.empty()};
    if (segments.empty())
      segments = {&whole, 1};
    if (!verify) {
      AbandonVerify();
      for (auto* owner : batch)
        owner->AbandonVerify();
    }
    // ForwardInputs gathers its rows into x itself.
    if (embeddings) {
      if (embeddings != x.floats())
        Check(hipMemcpyAsync(
            x.data, embeddings, n * c.hidden * 4,
            on_device ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice, s));
    } else {
      Check(hipMemcpyAsync(ids.data, tokens.data(), tokens.size_bytes(),
                           hipMemcpyHostToDevice, s));
      gpu::Embed(w.embedding, static_cast<const std::uint32_t*>(ids.data),
                 x.floats(), n, s);
    }
    if (!groups.empty()) {
      if (decision_group_bytes < groups.size_bytes()) {
        decision_groups = Buffer(groups.size_bytes());
        decision_group_bytes = groups.size_bytes();
      }
      Check(hipMemcpyAsync(decision_groups.data, groups.data(),
                           groups.size_bytes(), hipMemcpyHostToDevice, s));
    }
    // A decision prompt's arithmetic must not depend on the prompts sharing
    // its pass, so its projections never split K by the pass's tile count.
    const gpu::DenseWorkspace workspace{
        quantized.data, static_cast<unsigned*>(row_max.data),
        c.decision ? nullptr : split_partial.floats(),
        static_cast<unsigned*>(split_tickets.data)};
    auto dense = [&](const Tensor& weight, const float* input, float* output,
                     int count, hipStream_t stream) {
      gpu::Dense(weight, input, output, count, stream, workspace);
    };
    auto norm = [&](const float* input, const Tensor& weight, float* output,
                    std::size_t count) {
      gpu::LaunchBatchedRMSNorm(input, static_cast<const float*>(weight.data),
                                output, nullptr, count, weight.cols, c.eps, s);
    };
    // Only the frontier row leaves the last layer, so trailing layers skip
    // rows nothing reads. Walking back, a convolution needs conv_width - 1
    // earlier rows for its outputs and history, and an attention layer
    // needs every row for its K/V cache (a sliding one also for its ring).
    // Layer i reads the last live_in[i] rows and updates the last
    // live_out[i] rows of the residual stream.
    const auto L = c.layers.size();
    std::vector<std::size_t> live_in(L, n), live_out(L, n);
    // Drafting: the drafter reads every row's features (and a verification
    // every row's logits), so the feature layers keep every row. Batched
    // decode never drafts and feeds no drafter: a session that decodes alone
    // again restarts its drafter context there (the pinned rows stay).
    const auto& feature_after = model->impl_->feature_after;
    const bool features = draft && !c.decision && batch.empty();
    if (batch.empty() && !c.decision && !verify) {
      std::size_t need = 1;
      for (std::size_t i = L; i-- > 0;) {
        if (c.layers[i] == LayerType::kSlidingAttention)
          break;
        live_out[i] = std::min(n, need);
        if (c.layers[i] == LayerType::kFullAttention)
          break;
        need = std::min(n, need + c.conv_width - 1);
        live_in[i] = need;
      }
      if (features) {
        // Layer i + 1 reads the live_out[i] rows layer i normalized (in the
        // split layout of that many rows), so the layer after the last
        // feature reads every row too.
        const auto last = feature_after.back();
        for (std::size_t i = 0; i <= last; ++i)
          live_in[i] = live_out[i] = n;
        if (last + 1 < L)
          live_in[last + 1] = n;
      }
    }
    const auto feature_floats = features ? feature_after.size() * c.hidden : 0;
    // Copies the residual stream after layer i into its feature, every row.
    auto capture = [&](std::size_t i) {
      for (std::size_t f = 0; f < feature_after.size(); ++f)
        if (feature_after[f] == i)
          Check(hipMemcpy2DAsync(
              draft->feats.floats() + f * c.hidden, feature_floats * 4,
              x.floats(), std::size_t(c.hidden) * 4, std::size_t(c.hidden) * 4,
              n, hipMemcpyDeviceToDevice, s));
    };
    // x += post(branch), then z = norm(x), as FP16 for the next projections
    // when they all read FP16 prompt inputs, over the last rows rows.
    // Returns whether z was converted.
    auto residual_norm =
        [&](const float* branch, const Tensor* post, const Tensor* next,
            std::span<const gpu::Output> consumers, std::size_t rows) {
          const auto o = (n - rows) * c.hidden;
          if (branch)
            branch += o;
          float *xr = x.floats() + o, *zr = z.floats() + o;
          const bool split =
              next && !verify && gpu::SharesSplit(consumers, rows, workspace);
          if (gpu::ResidualNorm(branch, post && post->data ? post : nullptr, xr,
                                next, zr, rows, c.hidden, c.eps, split, s,
                                workspace))
            return split;
          if (branch) {
            if (post && post->data)
              norm(branch, *post, out.floats() + o, rows);
            gpu::LaunchBatchedResidualAdd(
                xr, post && post->data ? out.floats() + o : branch, xr, rows,
                c.hidden, s);
          }
          if (next)
            norm(xr, *next, zr, rows);
          return false;
        };
    // Projections reading the normalized input of layer i's mixer, into its
    // last live_in[i] rows.
    std::array<gpu::Output, 4> mixer;
    std::span<const gpu::Output> inputs;
    const auto mixer_inputs = [&](std::size_t i) {
      const auto& l = w.layers[i];
      const auto o = n - live_in[i];
      if (c.layers[i] == LayerType::kConvolution) {
        mixer[0] = {&l.in_proj, verify ? VerifyProjection(i)
                                       : p.floats() + o * 3 * c.hidden};
        return std::span<const gpu::Output>(mixer.data(), 1);
      }
      mixer = {{{&l.q, q.floats()},
                {&l.k, k.floats()},
                {&l.v, v.floats()},
                {&l.attn_gate, gate.floats()}}};
      return std::span<const gpu::Output>(mixer);
    };
    inputs = mixer_inputs(0);
    bool split =
        residual_norm(nullptr, nullptr, &w.layers[0].norm, inputs, live_in[0]);
    for (std::size_t i = 0; i < c.layers.size(); ++i) {
      const auto& l = w.layers[i];
      const auto rows_in = live_in[i], rows_out = live_out[i];
      const auto o_in = n - rows_in, o = n - rows_out;
      if (verify && c.layers[i] == LayerType::kConvolution) {
        // The decode's convolution of each row; the history keeps the rows
        // CommitVerify accepts.
        gpu::ProjectRows(inputs, z.floats(), int(n), s);
        gpu::ShortConv(VerifyProjection(i),
                       static_cast<const float*>(l.conv.data),
                       states[i].conv.floats(), a.floats(), int(n), c.hidden,
                       c.conv_width, s, false);
        gpu::DenseRows(l.out_proj, a.floats(), out.floats(), int(n), s);
      } else if (verify) {
        // Each row attends as its one-token decode would, after the rows
        // before it.
        gpu::ProjectRows(inputs, z.floats(), int(n), s);
        const bool swa = c.layers[i] == LayerType::kSlidingAttention;
        const auto* factors =
            swa ? nullptr : static_cast<const float*>(w.rope_freqs.data);
        auto& state = states[i];
        const auto stride = std::size_t(c.kv_heads[i]) * c.head_dim;
        const float* table = frequencies.floats() + (swa ? c.head_dim / 2 : 0);
        auto* ck = state.k.halves();
        auto* cv = state.v.halves();
        for (std::size_t row = 0; row < n; ++row) {
          const auto at = position + std::uint32_t(row);
          auto* qr = q.floats() + row * c.heads * c.head_dim;
          gpu::DecodeHeads(
              qr, k.floats() + row * stride, v.floats() + row * stride,
              static_cast<const float*>(l.q_norm.data),
              static_cast<const float*>(l.k_norm.data), table, factors, ck, cv,
              c.heads, c.kv_heads[i], c.head_dim, at, state.capacity, c.eps, s);
          const auto slot = at % state.capacity * stride;
          gpu::Attention(qr, ck + slot, cv + slot,
                         gate.floats() + row * c.heads, ck, cv,
                         a.floats() + row * c.heads * c.head_dim, 1, c.heads,
                         c.kv_heads[i], c.head_dim, at, state.capacity,
                         swa ? c.window : 0, s, attention_scratch.floats());
        }
        gpu::DenseRows(l.attn_out, a.floats(), out.floats(), int(n), s);
      } else if (c.layers[i] == LayerType::kConvolution) {
        gpu::Project(inputs, z.floats() + o_in * c.hidden, rows_in, s,
                     workspace, split);
        if (c.decision)
          // Every prompt starts from the zeroed history, left unchanged.
          for (const auto& seg : segments)
            gpu::ShortConv(p.floats() + seg.begin * 3 * c.hidden,
                           static_cast<const float*>(l.conv.data),
                           states[i].conv.floats(),
                           a.floats() + seg.begin * c.hidden, seg.rows,
                           c.hidden, c.conv_width, s, false);
        else if (batch.empty()) {
          // Rows before the first live one are not read: outputs that
          // would need them are not live either.
          gpu::ShortConv(p.floats() + o_in * 3 * c.hidden,
                         static_cast<const float*>(l.conv.data),
                         states[i].conv.floats(), a.floats() + o_in * c.hidden,
                         rows_in, c.hidden, c.conv_width, s);
        } else
          for (std::size_t row = 0; row < batch.size(); ++row) {
            gpu::ShortConv(p.floats() + row * 3 * c.hidden,
                           static_cast<const float*>(l.conv.data),
                           batch[row]->states[i].conv.floats(),
                           a.floats() + row * c.hidden, 1, c.hidden,
                           c.conv_width, s);
          }
        dense(l.out_proj, a.floats() + o * c.hidden,
              out.floats() + o * c.hidden, rows_out, s);
      } else {
        gpu::Project(inputs, z.floats(), n, s, workspace, split);
        // Rows normalize, rotate and store K/V in one launch (per decode
        // row).
        const bool rows = !batch.empty() || (n == 1 && !c.decision);
        const bool swa = c.layers[i] == LayerType::kSlidingAttention;
        const auto* factors =
            swa ? nullptr : static_cast<const float*>(w.rope_freqs.data);
        const auto attend = [&](Impl& owner, std::size_t row, std::size_t count,
                                bool masked = false) {
          auto& state = owner.states[i];
          const auto stride = std::size_t(c.kv_heads[i]) * c.head_dim;
          auto* qr = q.floats() + row * c.heads * c.head_dim;
          auto* kr = k.floats() + row * stride;
          auto* vr = v.floats() + row * stride;
          auto* ck = state.k.halves();
          auto* cv = state.v.halves();
          const float* table =
              frequencies.floats() + (swa ? c.head_dim / 2 : 0);
          auto* gr = gate.floats() + row * c.heads;
          auto* ar = a.floats() + row * c.heads * c.head_dim;
          if (rows) {
            gpu::DecodeHeads(
                qr, kr, vr, static_cast<const float*>(l.q_norm.data),
                static_cast<const float*>(l.k_norm.data), table, factors, ck,
                cv, c.heads, c.kv_heads[i], c.head_dim, owner.position,
                state.capacity, c.eps, s);
            const auto slot = owner.position % state.capacity * stride;
            gpu::Attention(qr, ck + slot, cv + slot, gr, ck, cv, ar, 1, c.heads,
                           c.kv_heads[i], c.head_dim, owner.position,
                           state.capacity, swa ? c.window : 0, s,
                           owner.attention_scratch.floats());
            return;
          }
          // Full-attention rows never wrap, so the chunk is packed in place.
          // A sliding ring is written only after attention read its history.
          // Decision prompts start at position 0, after earlier prompts' rows.
          const auto base = c.decision ? 0 : owner.position;
          gpu::Half* kc = swa ? chunk_k.halves() + row * stride
                              : ck + (owner.position + row) * stride;
          gpu::Half* vc = swa ? chunk_v.halves() + row * stride
                              : cv + (owner.position + row) * stride;
          gpu::PromptHeads(qr, kr, vr, static_cast<const float*>(l.q_norm.data),
                           static_cast<const float*>(l.k_norm.data), table,
                           factors, kc, vc, count, c.heads, c.kv_heads[i],
                           c.head_dim, base, c.eps, s);
          if (c.decision && !swa)
            gpu::BidirectionalAttention(
                qr, kc, vc, gr, ar, count, c.heads, c.kv_heads[i], s,
                masked
                    ? static_cast<const std::int32_t*>(decision_groups.data) +
                          row
                    : nullptr);
          else {
            // Only the last rows_out queries are live; the earlier chunk rows
            // are already in the (full-attention) cache.
            const auto skip = count - std::min(count, rows_out);
            gpu::Attention(qr + skip * c.heads * c.head_dim, kc + skip * stride,
                           vc + skip * stride, gr + skip * c.heads, ck, cv,
                           ar + skip * c.heads * c.head_dim, count - skip,
                           c.heads, c.kv_heads[i], c.head_dim, base + skip,
                           state.capacity, swa ? c.window : 0, s,
                           owner.attention_scratch.floats());
          }
          // A decision pass has no later rows to read the ring.
          if (swa && !c.decision)
            gpu::StoreKV(kc, vc, ck, cv, count, stride, owner.position,
                         state.capacity, s);
        };
        if (c.decision)
          for (const auto& seg : segments)
            attend(*this, seg.begin, seg.rows, seg.masked);
        else if (batch.empty())
          attend(*this, 0, n);
        else
          for (std::size_t row = 0; row < batch.size(); ++row)
            attend(*batch[row], row, 1);
        dense(l.attn_out, a.floats() + o * c.heads * c.head_dim,
              out.floats() + o * c.hidden, rows_out, s);
      }
      const gpu::Output ffn[] = {{&l.gate, ff_gate.floats()},
                                 {&l.up, ff_up.floats()}};
      split =
          residual_norm(out.floats(), &l.post_norm, &l.ffn_norm, ffn, rows_out);
      if (verify)
        gpu::ProjectFfnRows(l.gate, l.up, l.down, z.floats(), ff_gate.floats(),
                            ff_up.floats(), out.floats(), int(n), s);
      else
        gpu::ProjectFfn(l.gate, l.up, l.down, z.floats() + o * c.hidden,
                        ff_gate.floats(), ff_up.floats(),
                        out.floats() + o * c.hidden, rows_out, s, workspace,
                        split);
      const bool last = i + 1 == c.layers.size();
      if (!last)
        inputs = mixer_inputs(i + 1);
      split = residual_norm(out.floats(), &l.post_ffn_norm,
                            last ? nullptr : &w.layers[i + 1].norm, inputs,
                            rows_out);
      if (features)
        capture(i);
    }
    if (verify) {
      // Every row's normed output and logits; CommitVerify takes the kept
      // ones' state.
      norm(x.floats(), w.output_norm, z.floats(), n);
      gpu::DenseRows(w.output, z.floats(), draft->verify_logits.floats(),
                     int(n), s);
      Check(hipGetLastError());
      Check(hipStreamSynchronize(s));
      draft->verify_rows = n;
      return;
    }
    if (batch.empty()) {
      norm(x.floats() + (n - 1) * c.hidden, w.output_norm, frontier.floats(),
           1);
      logits_ready = output_logits;
      if (output_logits)
        dense(w.output, frontier.floats(), logits.floats(), 1, s);
    } else {
      norm(x.floats(), w.output_norm, z.floats(), n);
      if (output_logits)
        dense(w.output, z.floats(), logits.floats(), n, s);
      for (std::size_t row = 0; row < batch.size(); ++row) {
        Check(hipMemcpyAsync(
            batch[row]->frontier.data, z.floats() + row * c.hidden,
            std::size_t(c.hidden) * 4, hipMemcpyDeviceToDevice, s));
        if (row && output_logits)
          Check(hipMemcpyAsync(
              batch[row]->logits.data, logits.floats() + row * c.vocab,
              std::size_t(c.vocab) * 4, hipMemcpyDeviceToDevice, s));
      }
    }
    Check(hipGetLastError());
    Check(hipStreamSynchronize(s));
    if (features)
      InjectFeatures(n, batch);
    if (batch.empty())
      position += n;
    else
      for (auto* row : batch) {
        ++row->position;
        row->logits_ready = output_logits;
      }
  }
};

// NPU sessions: input history over the model's shared npu::Engine.
struct Session::Npu {
  std::shared_ptr<Model> model;
  std::uint32_t context;
  // Inputs so far: token ids, or npu::Engine::kRowBase + k for embedding row k
  // of `rows`.
  std::vector<std::uint32_t> tokens;
  std::vector<float> rows;
  std::vector<float> logits;
  bool logits_ready{}, poisoned{};
  // Final hidden state of the last row, read on demand (host memory: the
  // audio voice runs on the host too).
  std::vector<float> hidden;
  bool hidden_ready{};
  const float* Hidden() {
    hidden.resize(model->config().hidden);
    if (!hidden_ready) {
      model->impl_->npu->Hidden(this, hidden);
      hidden_ready = true;
    }
    return hidden.data();
  }

  Npu(std::shared_ptr<Model> m, std::uint32_t ctx)
      : model(std::move(m)), context(ctx) {
    logits.assign(model->config().vocab, 0.0f);
  }
  ~Npu() {
    if (model->impl_->npu)
      model->impl_->npu->Release(this);
  }
  void Run(std::span<const std::uint32_t> run, bool want_logits) {
    const auto& c = model->config();
    if (poisoned)
      throw std::runtime_error(
          "LFM3 session requires Reset after a device error");
    if (run.empty() || run.size() > context - tokens.size())
      throw std::invalid_argument(
          "invalid LFM3 token count or context exhausted");
    for (auto t : run)
      if (t >= c.vocab)
        throw std::invalid_argument("LFM3 token out of range");
    Advance(run, want_logits);
  }
  // Embedding rows (hidden floats each) as inputs.
  void RunRows(std::span<const float> r, bool want_logits) {
    const auto H = model->config().hidden;
    if (r.empty() || r.size() % H)
      throw std::invalid_argument("LFM3 embedding rows must be whole");
    const std::size_t n = r.size() / H, first = rows.size() / H;
    if (n > context - tokens.size())
      throw std::invalid_argument("LFM3 context exhausted");
    rows.insert(rows.end(), r.begin(), r.end());
    std::vector<std::uint32_t> ids(n);
    for (std::size_t i = 0; i < n; ++i)
      ids[i] = npu::Engine::kRowBase + std::uint32_t(first + i);
    Advance(ids, want_logits);
  }
  void Advance(std::span<const std::uint32_t> run, bool want_logits) {
    try {
      model->impl_->npu->RunMixed(
          this, tokens, run, rows.data(),
          want_logits ? std::span(logits) : std::span<float>{});
    } catch (...) {
      poisoned = true;
      throw;
    }
    tokens.insert(tokens.end(), run.begin(), run.end());
    logits_ready = want_logits;
    hidden_ready = false;
  }
  void Speculate(std::uint32_t token) {
    if (!poisoned && tokens.size() < context)
      model->impl_->npu->Speculate(this, tokens, token);
  }
  // Logits of the last row when the pass that wrote it did not ask: replay.
  void EnsureLogits() {
    if (logits_ready || tokens.empty())
      return;
    std::vector<std::uint32_t> all = std::move(tokens);
    tokens.clear();
    model->impl_->npu->Release(this);
    Advance(all, true);  // rows keep their indices
  }
};
[[noreturn]] void NpuUnsupported(const char* what) {
  throw std::invalid_argument(std::string("LFM3 on the NPU does not support ") +
                              what);
}
Session::Session(std::shared_ptr<Model> m, std::uint32_t context) {
  if (m->OnNpu())
    npu_ = std::make_unique<Npu>(std::move(m), context);
  else
    impl_ = std::make_unique<Impl>(std::move(m), context);
}
Session::~Session() {
  if (impl_)
    (void)hipStreamSynchronize(impl_->stream.value);
}
std::unique_ptr<Session> Model::CreateSession(std::uint32_t context,
                                              std::string* error) {
  try {
    if (!context || context > config().context)
      throw std::invalid_argument("invalid LFM3 context");
    auto session =
        std::unique_ptr<Session>(new Session(shared_from_this(), context));
    if (!session->Reset(error))
      return nullptr;
    return session;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}
bool Session::ForwardDecision(std::span<const std::uint32_t> tokens,
                              std::span<const float> embeddings,
                              std::span<float> logits, std::string* error) {
  // The final row over the whole vocabulary.
  if (tokens.empty()) {
    if (error)
      *error = "invalid d1 prompt, embeddings or logits";
    return false;
  }
  const std::uint32_t last = tokens.size() - 1;
  const DecisionPrompt prompt{tokens.size(), {}, {&last, 1}};
  return ForwardDecisions(tokens, embeddings, {&prompt, 1}, {}, logits, error);
}
bool Session::ForwardDecision(std::span<const std::uint32_t> tokens,
                              std::span<const float> embeddings,
                              std::span<const std::int32_t> groups,
                              std::span<const std::uint32_t> positions,
                              std::span<const std::uint32_t> vocabulary,
                              std::span<float> logits, std::string* error) {
  const DecisionPrompt prompt{tokens.size(), groups, positions};
  return ForwardDecisions(tokens, embeddings, {&prompt, 1}, vocabulary, logits,
                          error);
}
// d1 on the NPU: each prompt is one bidirectional prefill from position 0
// (npu::Decider), the answer rows through the LM head on the NPU.
bool Session::NpuDecisions(std::span<const std::uint32_t> tokens,
                           std::span<const float> embeddings,
                           std::span<const DecisionPrompt> prompts,
                           std::span<const std::uint32_t> vocabulary,
                           std::span<float> logits, std::string* error) {
  try {
    auto& model = *npu_->model;
    const auto& c = model.config();
    auto* decider = model.impl_->decider.get();
    if (!decider)
      throw std::invalid_argument("use the decision API for d1 models only");
    const std::size_t H = c.hidden, columns = vocabulary.empty()
                                                  ? c.vocab
                                                  : vocabulary.size();
    std::size_t rows = 0, slots = 0;
    for (const auto& prompt : prompts)
      rows += prompt.rows, slots += prompt.positions.size();
    if (tokens.empty() || prompts.empty() || rows != tokens.size() ||
        logits.size() != slots * columns ||
        (!embeddings.empty() && embeddings.size() != tokens.size() * H))
      throw std::invalid_argument(
          "invalid d1 prompt, groups, slots or readout");
    for (auto id : vocabulary)
      if (id >= c.vocab)
        throw std::invalid_argument("d1 vocabulary ID out of range");
    std::size_t begin = 0, slot = 0;
    std::vector<float> x, full;
    for (const auto& prompt : prompts) {
      const auto& g = prompt.groups;
      const auto& p = prompt.positions;
      if (!prompt.rows || p.empty() || p.size() > prompt.rows ||
          (!g.empty() && g.size() != prompt.rows))
        throw std::invalid_argument(
            "invalid d1 prompt, groups, slots or readout");
      for (std::size_t i = 0; i < p.size(); ++i)
        if (p[i] >= prompt.rows || (i && p[i - 1] >= p[i]))
          throw std::invalid_argument(
              "d1 slots must be increasing prompt positions");
      // a lone question sees the entire prompt (as the GPU path)
      const bool packed = std::any_of(g.begin(), g.end(), [&](auto group) {
        return group > 0 && group != g.back();
      });
      x.resize(prompt.rows * H);
      for (std::size_t r = 0; r < prompt.rows; ++r) {
        if (!embeddings.empty()) {
          std::copy_n(embeddings.data() + (begin + r) * H, H, x.data() + r * H);
        } else {
          if (tokens[begin + r] >= c.vocab)
            throw std::invalid_argument("d1 token out of range");
          DecodeRow(model.impl_->weights.embedding, tokens[begin + r],
                    std::span(x).subspan(r * H, H));
        }
      }
      full.resize(p.size() * c.vocab);
      decider->Decide(x, std::uint32_t(prompt.rows),
                      packed ? g : std::span<const std::int32_t>{}, p, full);
      for (std::size_t i = 0; i < p.size(); ++i, ++slot)
        for (std::size_t j = 0; j < columns; ++j)
          logits[slot * columns + j] =
              full[i * c.vocab + (vocabulary.empty() ? j : vocabulary[j])];
      begin += prompt.rows;
    }
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
bool Session::ForwardDecisions(std::span<const std::uint32_t> tokens,
                               std::span<const float> embeddings,
                               std::span<const DecisionPrompt> prompts,
                               std::span<const std::uint32_t> vocabulary,
                               std::span<float> logits, std::string* error) {
  if (npu_)
    return NpuDecisions(tokens, embeddings, prompts, vocabulary, logits, error);
  try {
    const auto& c = impl_->model->config();
    const auto columns = vocabulary.empty() ? c.vocab : vocabulary.size();
    std::size_t rows = 0, slots = 0;
    for (const auto& prompt : prompts) {
      rows += prompt.rows;
      slots += prompt.positions.size();
    }
    if (!c.decision || tokens.empty() || prompts.empty() ||
        rows != tokens.size() || tokens.size() > impl_->context ||
        logits.size() != slots * columns ||
        (!embeddings.empty() && embeddings.size() != tokens.size() * c.hidden))
      throw std::invalid_argument(
          "invalid d1 prompt, groups, slots or readout");
    for (auto id : tokens)
      if (id >= c.vocab)
        throw std::invalid_argument("d1 token out of range");
    for (auto id : vocabulary)
      if (id >= c.vocab)
        throw std::invalid_argument("d1 vocabulary ID out of range");
    // Prompts lie side by side; their groups and answer rows are joined.
    std::vector<Impl::Segment> segments;
    std::vector<std::int32_t> groups;
    std::vector<std::uint32_t> positions;
    bool masked = false;
    for (const auto& prompt : prompts) {
      const auto begin =
          segments.empty() ? 0 : segments.back().begin + segments.back().rows;
      const auto& g = prompt.groups;
      const auto& p = prompt.positions;
      if (!prompt.rows || p.empty() || p.size() > prompt.rows ||
          (!g.empty() && g.size() != prompt.rows))
        throw std::invalid_argument(
            "invalid d1 prompt, groups, slots or readout");
      for (std::size_t i = 0; i < p.size(); ++i)
        if (p[i] >= prompt.rows || (i && p[i - 1] >= p[i]))
          throw std::invalid_argument(
              "d1 slots must be increasing prompt positions");
      for (std::size_t i = 0; i < g.size(); ++i)
        if (g[i] == 0 || g[i] < -1 || g[i] > 128 || (i && g[i] < g[i - 1]))
          throw std::invalid_argument(
              "d1 groups must be a state prefix and ordered positive question "
              "IDs");
      // A lone question sees the entire prompt. Keep its original unmasked
      // specialization, including its FP32 arithmetic and scheduling.
      const bool packed = std::any_of(g.begin(), g.end(), [&](auto group) {
        return group > 0 && group != g.back();
      });
      segments.push_back({begin, prompt.rows, packed});
      masked = masked || packed;
      for (auto at : p)
        positions.push_back(std::uint32_t(begin + at));
    }
    if (masked) {
      groups.assign(tokens.size(), -1);
      for (std::size_t i = 0; i < prompts.size(); ++i)
        if (segments[i].masked)
          std::copy(prompts[i].groups.begin(), prompts[i].groups.end(),
                    groups.begin() + segments[i].begin);
    }
    // A decision pass runs every row at once: grow the rows only when needed.
    if (impl_->rows < tokens.size() || impl_->poisoned) {
      auto state = std::make_unique<Impl>(
          impl_->model, impl_->context, std::max(kPrefillChunk, tokens.size()));
      impl_.swap(state);
    }
    if (!Reset(error))
      return false;
    impl_->Run(tokens, false, {},
               embeddings.empty() ? nullptr : embeddings.data(),
               embeddings.empty() ? 0 : tokens.size(), false, groups, segments);
    const auto stream = impl_->stream.value;
    const auto& w = impl_->model->impl_->weights;
    const auto grow = [](Buffer& buffer, std::size_t& capacity,
                         std::size_t bytes) -> Buffer& {
      if (capacity < bytes) {
        buffer = Buffer(bytes);
        capacity = bytes;
      }
      return buffer;
    };
    auto& d = *impl_;
    auto& indices = grow(
        d.decision_indices, d.decision_capacity[0],
        std::max(positions.size(), vocabulary.size()) * sizeof(std::uint32_t));
    auto& hidden = grow(d.decision_hidden, d.decision_capacity[1],
                        positions.size() * c.hidden * 4);
    auto& projected =
        grow(d.decision_projected, d.decision_capacity[2], logits.size_bytes());
    Check(hipMemcpyAsync(indices.data, positions.data(),
                         positions.size() * sizeof(std::uint32_t),
                         hipMemcpyHostToDevice, stream));
    Tensor states{impl_->x.data, core::GgmlType::kF32, c.hidden,
                  std::uint32_t(tokens.size()), tokens.size() * c.hidden * 4};
    gpu::SelectRows(states, static_cast<const std::uint32_t*>(indices.data),
                    hidden.data, positions.size(), stream);
    gpu::LaunchBatchedRMSNorm(
        hidden.floats(), static_cast<const float*>(w.output_norm.data),
        hidden.floats(), nullptr, positions.size(), c.hidden, c.eps, stream);
    Tensor head = w.output;
    if (!vocabulary.empty()) {
      auto& selected = grow(d.decision_selected, d.decision_capacity[3],
                            vocabulary.size() * (head.bytes / head.rows));
      Check(hipMemcpyAsync(indices.data, vocabulary.data(),
                           vocabulary.size_bytes(), hipMemcpyHostToDevice,
                           stream));
      gpu::SelectRows(head, static_cast<const std::uint32_t*>(indices.data),
                      selected.data, vocabulary.size(), stream);
      head = {selected.data, head.type, head.cols,
              std::uint32_t(vocabulary.size()),
              vocabulary.size() * (head.bytes / head.rows)};
    }
    // Each prompt projects its own slots, as in a pass of its own: the
    // arithmetic of the head depends on the number of rows.
    std::size_t slot = 0;
    for (const auto& prompt : prompts) {
      const auto count = prompt.positions.size();
      gpu::Dense(head, hidden.floats() + slot * c.hidden,
                 projected.floats() + slot * columns, int(count), stream,
                 {impl_->quantized.data});
      slot += count;
    }
    Check(hipMemcpyAsync(logits.data(), projected.data, logits.size_bytes(),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
void Session::Speculate(std::uint32_t token) {
  if (npu_)
    npu_->Speculate(token);
}
bool Session::Forward(std::span<const std::uint32_t> tokens,
                      std::span<float> logits, std::string* error) {
  if (npu_) {
    try {
      if (!logits.empty() && logits.size() != npu_->logits.size())
        throw std::invalid_argument("invalid LFM3 logit count");
      if (hooks_)
        hooks_->BeforeWrite(Position(),
                            Position() + std::uint32_t(tokens.size()));
      npu_->Run(tokens, !logits.empty());
      if (!logits.empty())
        std::copy(npu_->logits.begin(), npu_->logits.end(), logits.begin());
      return true;
    } catch (const std::exception& e) {
      if (error)
        *error = e.what();
      return false;
    }
  }
  try {
    const auto& c = impl_->model->config();
    if (c.decision)
      throw std::invalid_argument("use the decision API for d1 models");
    if (impl_->poisoned)
      throw std::runtime_error(
          "LFM3 session requires Reset after a device error");
    if (tokens.empty() || tokens.size() > impl_->context - impl_->position ||
        (!logits.empty() && logits.size() != c.vocab))
      throw std::invalid_argument(
          "invalid LFM3 token/logit count or context exhausted");
    for (auto t : tokens)
      if (t >= c.vocab)
        throw std::invalid_argument("LFM3 token out of range");
    if (hooks_)
      hooks_->BeforeWrite(impl_->position,
                          impl_->position + std::uint32_t(tokens.size()));
    for (std::size_t offset = 0; offset < tokens.size();
         offset += Impl::kChunk) {
      auto count = std::min(Impl::kChunk, tokens.size() - offset);
      try {
        impl_->Run(tokens.subspan(offset, count),
                   !logits.empty() && offset + count == tokens.size());
      } catch (...) {
        impl_->poisoned = true;
        throw;
      }
    }
    if (!logits.empty())
      Check(hipMemcpy(logits.data(), impl_->logits.data, logits.size_bytes(),
                      hipMemcpyDeviceToHost));
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
bool Session::ForwardEmbeddings(std::span<const float> rows, bool on_device,
                                std::span<float> logits, std::string* error) {
  if (npu_) {
    try {
      // NPU sessions take host rows (callers keep rows on the host for this
      // backbone).
      (void)on_device;
      if (hooks_)
        hooks_->BeforeWrite(
            Position(),
            Position() +
                std::uint32_t(rows.size() / npu_->model->config().hidden));
      npu_->RunRows(rows, !logits.empty());
      if (!logits.empty())
        std::copy(npu_->logits.begin(), npu_->logits.end(), logits.begin());
      return true;
    } catch (const std::exception& e) {
      if (error)
        *error = e.what();
      return false;
    }
  }
  try {
    const auto& c = impl_->model->config();
    if (c.decision)
      throw std::invalid_argument("use the decision API for d1 models");
    if (impl_->poisoned)
      throw std::runtime_error(
          "LFM3 session requires Reset after a device error");
    const auto n = rows.size() / c.hidden;
    if (!n || rows.size() % c.hidden || n > impl_->context - impl_->position ||
        (!logits.empty() && logits.size() != c.vocab))
      throw std::invalid_argument(
          "invalid LFM3 embedding/logit count or context exhausted");
    if (hooks_)
      hooks_->BeforeWrite(impl_->position, impl_->position + std::uint32_t(n));
    for (std::size_t offset = 0; offset < n; offset += Impl::kChunk) {
      const auto count = std::min(Impl::kChunk, n - offset);
      try {
        impl_->Run({}, !logits.empty() && offset + count == n, {},
                   rows.data() + offset * c.hidden, count, on_device);
      } catch (...) {
        impl_->poisoned = true;
        throw;
      }
    }
    if (!logits.empty())
      Check(hipMemcpy(logits.data(), impl_->logits.data, logits.size_bytes(),
                      hipMemcpyDeviceToHost));
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
bool Session::ForwardInputs(std::span<const Input> inputs,
                            std::span<float> logits, std::string* error) {
  if (npu_) {
    // One mixed prefill: token ids and embedding rows (host) in prompt order.
    try {
      auto& x = *npu_;
      const auto& c = x.model->config();
      std::vector<std::uint32_t> all;
      for (const auto& input : inputs) {
        for (auto t : input.tokens)
          if (t >= c.vocab)
            throw std::invalid_argument("LFM3 token out of range");
        all.insert(all.end(), input.tokens.begin(), input.tokens.end());
        if (!input.rows.empty()) {
          if (input.rows.size() % c.hidden)
            throw std::invalid_argument("LFM3 embedding rows must be whole");
          const std::size_t first = x.rows.size() / c.hidden,
                            n = input.rows.size() / c.hidden;
          x.rows.insert(x.rows.end(), input.rows.begin(), input.rows.end());
          for (std::size_t i = 0; i < n; ++i)
            all.push_back(npu::Engine::kRowBase + std::uint32_t(first + i));
        }
      }
      if (all.empty() || all.size() > x.context - x.tokens.size())
        throw std::invalid_argument(
            "invalid LFM3 input count or context exhausted");
      if (hooks_)
        hooks_->BeforeWrite(Position(), Position() + std::uint32_t(all.size()));
      x.Advance(all, !logits.empty());
      if (!logits.empty())
        std::copy(x.logits.begin(), x.logits.end(), logits.begin());
      return true;
    } catch (const std::exception& e) {
      if (error)
        *error = e.what();
      return false;
    }
  }
  try {
    auto& d = *impl_;
    const auto& w = d.model->impl_->weights;
    const auto& c = w.config;
    const std::size_t H = c.hidden;
    if (c.decision)
      throw std::invalid_argument("use the decision API for d1 models");
    if (d.poisoned)
      throw std::runtime_error(
          "LFM3 session requires Reset after a device error");
    std::size_t n = 0;
    for (const auto& input : inputs) {
      if (!input.tokens.empty() && !input.rows.empty())
        throw std::invalid_argument("an LFM3 input run is tokens or rows");
      if (input.rows.size() % H)
        throw std::invalid_argument("LFM3 embedding rows must be whole");
      for (auto t : input.tokens)
        if (t >= c.vocab)
          throw std::invalid_argument("LFM3 token out of range");
      n += input.tokens.size() + input.rows.size() / H;
    }
    if (!n || n > d.context - d.position ||
        (!logits.empty() && logits.size() != c.vocab))
      throw std::invalid_argument(
          "invalid LFM3 input/logit count or context exhausted");
    if (hooks_)
      hooks_->BeforeWrite(d.position, d.position + std::uint32_t(n));
    const auto s = d.stream.value;
    std::vector<std::uint32_t> ids;
    std::size_t run = 0, at = 0;  // next input row: inputs[run], row at
    for (std::size_t done = 0; done < n;) {
      const auto count = std::min(Impl::kChunk, n - done);
      try {
        // Token rows are embedded from one upload of their IDs; embedding
        // rows are copied into place.
        ids.clear();
        struct Part {
          std::size_t row, count, id;
          const float* rows;
        };
        std::vector<Part> parts;
        for (std::size_t row = 0; row < count;) {
          const auto& input = inputs[run];
          const auto size = input.tokens.size() + input.rows.size() / H;
          const auto take = std::min(size - at, count - row);
          if (take && input.rows.empty()) {
            parts.push_back({row, take, ids.size(), nullptr});
            ids.insert(ids.end(), input.tokens.begin() + std::ptrdiff_t(at),
                       input.tokens.begin() + std::ptrdiff_t(at + take));
          } else if (take)
            parts.push_back({row, take, 0, input.rows.data() + at * H});
          row += take;
          at += take;
          if (at == size) {
            ++run;
            at = 0;
          }
        }
        if (!ids.empty())
          Check(hipMemcpyAsync(d.ids.data, ids.data(), ids.size() * 4,
                               hipMemcpyHostToDevice, s));
        for (const auto& part : parts)
          if (part.rows)
            Check(hipMemcpyAsync(d.x.floats() + part.row * H, part.rows,
                                 part.count * H * 4, hipMemcpyHostToDevice, s));
          else
            gpu::Embed(w.embedding,
                       static_cast<const std::uint32_t*>(d.ids.data) + part.id,
                       d.x.floats() + part.row * H, int(part.count), s);
        d.Run({}, !logits.empty() && done + count == n, {}, d.x.floats(),
              count);
      } catch (...) {
        d.poisoned = true;
        throw;
      }
      done += count;
    }
    if (!logits.empty())
      Check(hipMemcpy(logits.data(), d.logits.data, logits.size_bytes(),
                      hipMemcpyDeviceToHost));
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
bool Session::ReadHidden(std::span<float> hidden, std::string* error) const {
  if (npu_) {
    try {
      const auto* h = npu_->Hidden();
      std::copy_n(
          h, std::min<std::size_t>(hidden.size(), npu_->model->config().hidden),
          hidden.begin());
      return true;
    } catch (const std::exception& e) {
      if (error)
        *error = e.what();
      return false;
    }
  }
  try {
    if (impl_->poisoned || !impl_->position ||
        hidden.size() != impl_->model->config().hidden)
      throw std::invalid_argument("invalid LFM3 hidden frontier");
    Check(hipMemcpy(hidden.data(), impl_->frontier.data, hidden.size_bytes(),
                    hipMemcpyDeviceToHost));
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
const float* Session::DeviceHidden() const {
  if (npu_) {
    try {
      return npu_->Hidden();  // host memory
    } catch (const std::exception&) {
      return nullptr;
    }
  }
  return impl_->frontier.floats();
}
void* Session::DeviceStream() const {
  return npu_ ? nullptr : impl_->stream.value;
}
bool Session::ForwardBatch(std::span<Session* const> sessions,
                           std::span<const std::uint32_t> tokens,
                           std::span<std::span<float>> outputs,
                           std::string* error) {
  if (!sessions.empty() && sessions.front() && sessions.front()->npu_) {
    // One engine context: the rows run one session after another.
    if (outputs.size() != sessions.size() || tokens.size() != sessions.size()) {
      if (error)
        *error = "invalid LFM3 decode batch shape";
      return false;
    }
    for (std::size_t i = 0; i < sessions.size(); ++i)
      if (!sessions[i] ||
          !sessions[i]->Forward(tokens.subspan(i, 1), outputs[i], error))
        return false;
    return true;
  }
  try {
    if (sessions.empty() || sessions.size() > kMaxBatch ||
        tokens.size() != sessions.size() || outputs.size() != sessions.size())
      throw std::invalid_argument("invalid LFM3 decode batch shape");
    std::vector<Impl*> batch;
    for (std::size_t i = 0; i < sessions.size(); ++i) {
      auto* session = sessions[i];
      if (!session || std::find(sessions.begin(), sessions.begin() + i,
                                session) != sessions.begin() + i)
        throw std::invalid_argument("duplicate or null LFM3 batch session");
      auto* state = session->impl_.get();
      if (state->model->config().decision || state->poisoned ||
          state->position >= state->context ||
          tokens[i] >= state->model->config().vocab ||
          outputs[i].size() != state->model->config().vocab ||
          (!batch.empty() && state->model != batch.front()->model))
        throw std::invalid_argument("incompatible LFM3 batch session");
      batch.push_back(state);
    }
    for (auto* session : sessions)
      if (session->hooks_)
        session->hooks_->BeforeWrite(session->impl_->position,
                                     session->impl_->position + 1);
    try {
      batch.front()->Run(tokens, true, batch);
      for (std::size_t i = 0; i < batch.size(); ++i)
        Check(hipMemcpy(outputs[i].data(), batch[i]->logits.data,
                        outputs[i].size_bytes(), hipMemcpyDeviceToHost));
    } catch (...) {
      for (auto* state : batch)
        state->poisoned = true;
      throw;
    }
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
bool Session::ForwardBatchInputs(std::span<Session* const> sessions,
                                 std::span<const std::uint32_t> tokens,
                                 std::span<const float* const> rows,
                                 bool logits, std::string* error) {
  if (!sessions.empty() && sessions.front() && sessions.front()->npu_) {
    if (tokens.size() != sessions.size()) {
      if (error)
        *error = "invalid LFM3 decode batch shape";
      return false;
    }
    for (std::size_t i = 0; i < sessions.size(); ++i) {
      auto* s = sessions[i];
      if (!s || !s->npu_)
        return false;
      try {
        if (s->hooks_)
          s->hooks_->BeforeWrite(s->Position(), s->Position() + 1);
        if (rows.size() > i && rows[i])  // a host row in place of the token
          s->npu_->RunRows(std::span(rows[i], s->npu_->model->config().hidden),
                           logits);
        else
          s->npu_->Run(tokens.subspan(i, 1), logits);
      } catch (const std::exception& e) {
        if (error)
          *error = e.what();
        return false;
      }
    }
    return true;
  }
  try {
    if (sessions.empty() || sessions.size() > kMaxBatch ||
        tokens.size() != sessions.size() || rows.size() != sessions.size())
      throw std::invalid_argument("invalid LFM3 decode batch shape");
    std::vector<Impl*> batch;
    for (std::size_t i = 0; i < sessions.size(); ++i) {
      auto* session = sessions[i];
      if (!session || std::find(sessions.begin(), sessions.begin() + i,
                                session) != sessions.begin() + i)
        throw std::invalid_argument("duplicate or null LFM3 batch session");
      auto* state = session->impl_.get();
      if (state->model->config().decision || state->poisoned ||
          state->position >= state->context ||
          (!rows[i] && tokens[i] >= state->model->config().vocab) ||
          (!batch.empty() && state->model != batch.front()->model))
        throw std::invalid_argument("incompatible LFM3 batch session");
      batch.push_back(state);
    }
    for (auto* session : sessions)
      if (session->hooks_)
        session->hooks_->BeforeWrite(session->impl_->position,
                                     session->impl_->position + 1);
    auto& front = *batch.front();
    const auto& w = front.model->impl_->weights;
    const auto H = w.config.hidden;
    const auto s = front.stream.value;
    try {
      // The inputs gather into the front session's staging rows.
      Check(hipMemcpyAsync(front.ids.data, tokens.data(), tokens.size_bytes(),
                           hipMemcpyHostToDevice, s));
      for (std::size_t i = 0; i < batch.size(); ++i) {
        auto* row = front.inputs.floats() + i * H;
        if (rows[i])
          Check(hipMemcpyAsync(row, rows[i], std::size_t(H) * 4,
                               hipMemcpyDeviceToDevice, s));
        else
          gpu::Embed(w.embedding,
                     static_cast<const std::uint32_t*>(front.ids.data) + i, row,
                     1, s);
      }
      front.Run({}, logits, batch, front.inputs.floats(), batch.size(), true);
    } catch (...) {
      for (auto* state : batch)
        state->poisoned = true;
      throw;
    }
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
bool Session::Reset(std::string* error) {
  if (npu_) {
    if (hooks_)
      hooks_->BeforeReset();
    npu_->tokens.clear();
    npu_->rows.clear();
    if (npu_->model->impl_->npu)
      npu_->model->impl_->npu->Release(npu_.get());
    npu_->logits_ready = false;
    npu_->poisoned = false;
    return true;
  }
  try {
    if (hooks_)
      hooks_->BeforeReset();
    Check(hipStreamSynchronize(impl_->stream.value));
    const auto& c = impl_->model->config();
    for (std::size_t i = 0; i < impl_->states.size(); ++i)
      if (impl_->states[i].conv.data)
        Check(hipMemsetAsync(impl_->states[i].conv.data, 0,
                             std::size_t(c.hidden) * (c.conv_width - 1) * 4,
                             impl_->stream.value));
    Check(hipStreamSynchronize(impl_->stream.value));
    impl_->position = 0;
    impl_->logits_ready = false;
    impl_->poisoned = false;
    impl_->RestartDraft();
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
std::uint32_t Session::Position() const {
  if (npu_)
    return std::uint32_t(npu_->tokens.size());
  return impl_->position;
}
void Session::SetContinuationHooks(ContinuationHooks* hooks) {
  hooks_ = hooks;
}
void* Session::ContinuationData(ContinuationTensor tensor,
                                std::size_t layer) const {
  if (npu_)
    NpuUnsupported("continuation rows");
  switch (tensor) {
    case ContinuationTensor::kLogits:
      return impl_->logits.data;
    case ContinuationTensor::kFrontier:
      return impl_->frontier.data;
    case ContinuationTensor::kConvolution:
      return impl_->states[layer].conv.data;
    case ContinuationTensor::kKey:
      return impl_->states[layer].k.data;
    case ContinuationTensor::kValue:
      return impl_->states[layer].v.data;
    case ContinuationTensor::kDraftKey:
      return impl_->draft ? impl_->draft->st.k[layer] : nullptr;
    case ContinuationTensor::kDraftValue:
      return impl_->draft ? impl_->draft->st.v[layer] : nullptr;
  }
  return nullptr;
}
std::uint32_t Session::DraftPinned() const {
  if (npu_ || !impl_->draft)
    return 0;
  const auto& st = impl_->draft->st;
  return std::uint32_t(std::min<std::size_t>(st.sink_valid, impl_->position));
}
std::uint32_t Session::RingCapacity(std::size_t layer) const {
  if (npu_)
    NpuUnsupported("continuation rows");
  return impl_->states[layer].capacity;
}
bool Session::IsCoherent() const {
  if (npu_)
    return !npu_->poisoned;
  return !impl_->poisoned;
}
void Session::PrepareLogits() {
  if (npu_)
    return npu_->EnsureLogits();
  impl_->EnsureLogits();
}
void Session::BeginRestore() {
  if (npu_)
    NpuUnsupported("continuation restore");
  Check(hipStreamSynchronize(impl_->stream.value));
  impl_->poisoned = true;
}
void Session::FinishRestore(std::uint32_t position, std::uint32_t pinned) {
  if (npu_)
    NpuUnsupported("continuation restore");
  impl_->position = position;
  impl_->logits_ready = true;
  impl_->poisoned = false;
  impl_->RestartDraft();
  if (impl_->draft)  // the pinned rows the restore loaded
    impl_->draft->st.sink_valid =
        std::min<std::size_t>({pinned, position, impl_->draft->st.sink});
}
namespace {
constexpr std::uint32_t kSnapshotMagic = 0x334d464c, kSnapshotVersion = 2;
constexpr std::size_t kSnapshotHeaderBytes = 32;
void WriteWord(std::span<std::uint8_t> data, std::size_t word,
               std::uint32_t value) {
  for (int i = 0; i < 4; ++i)
    data[word * 4 + i] = value >> (i * 8);
}
std::uint32_t ReadWord(std::span<const std::uint8_t> data, std::size_t word) {
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i)
    value |= std::uint32_t(data[word * 4 + i]) << (i * 8);
  return value;
}
// Counts only executed rows. Sliding rings are copied in physical order, so
// restoring after a wrap preserves the absolute-position modulo mapping.
std::uint32_t ConfigSignature(const Config& c) {
  std::uint32_t hash = 2166136261U;
  const auto mix = [&](std::uint32_t value) {
    for (int i = 0; i < 4; ++i)
      hash = (hash ^ ((value >> (8 * i)) & 255)) * 16777619U;
  };
  for (auto value :
       {c.hidden, c.intermediate, c.vocab, c.heads, c.head_dim, c.window,
        c.conv_width, std::bit_cast<std::uint32_t>(c.eps),
        std::bit_cast<std::uint32_t>(c.theta),
        std::bit_cast<std::uint32_t>(c.theta_swa)})
    mix(value);
  for (std::size_t i = 0; i < c.layers.size(); ++i) {
    mix(static_cast<std::uint32_t>(c.layers[i]));
    mix(c.kv_heads[i]);
  }
  return hash;
}
std::size_t StateBytes(const Config& c, std::uint32_t position) {
  std::size_t bytes =
      kSnapshotHeaderBytes + (std::size_t(c.hidden) + c.vocab) * 4;
  for (std::size_t i = 0; i < c.layers.size(); ++i)
    bytes += c.layers[i] == LayerType::kConvolution
                 ? std::size_t(c.hidden) * (c.conv_width - 1) * 4
                 : std::size_t(c.layers[i] == LayerType::kSlidingAttention
                                   ? std::min(position, c.window)
                                   : position) *
                       c.kv_heads[i] * c.head_dim * 2 * sizeof(gpu::Half);
  return bytes;
}
}  // namespace
std::size_t Session::SnapshotBytes() const {
  if (npu_)
    return 0;
  return StateBytes(impl_->model->config(), impl_->position);
}
bool Session::ReadLogits(std::span<float> output, std::string* error) const {
  if (npu_) {
    try {
      if (npu_->poisoned || npu_->tokens.empty() ||
          output.size() != npu_->logits.size())
        throw std::invalid_argument("invalid LFM3 logit frontier");
      npu_->EnsureLogits();
      std::copy(npu_->logits.begin(), npu_->logits.end(), output.begin());
      return true;
    } catch (const std::exception& e) {
      if (error)
        *error = e.what();
      return false;
    }
  }
  try {
    const auto& c = impl_->model->config();
    if (impl_->poisoned || !impl_->position || output.size() != c.vocab)
      throw std::invalid_argument("invalid LFM3 logit frontier");
    impl_->EnsureLogits();
    Check(hipMemcpy(output.data(), impl_->logits.data, output.size_bytes(),
                    hipMemcpyDeviceToHost));
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
std::vector<std::uint8_t> Session::SaveSnapshot() const {
  if (npu_)
    NpuUnsupported("snapshots");
  if (impl_->poisoned)
    throw std::runtime_error("cannot snapshot a poisoned LFM3 session");
  const auto& c = impl_->model->config();
  std::vector<std::uint8_t> bytes(SnapshotBytes());
  const std::uint32_t header[]{kSnapshotMagic,
                               kSnapshotVersion,
                               impl_->context,
                               impl_->position,
                               c.hidden,
                               c.vocab,
                               std::uint32_t(c.layers.size()),
                               ConfigSignature(c)};
  for (std::size_t i = 0; i < 8; ++i)
    WriteWord(bytes, i, header[i]);
  auto offset = kSnapshotHeaderBytes;
  auto copy = [&](const void* source, std::size_t size) {
    if (size)
      Check(hipMemcpy(bytes.data() + offset, source, size,
                      hipMemcpyDeviceToHost));
    offset += size;
  };
  if (impl_->position) {
    std::vector<float> output(c.vocab);
    std::string error;
    if (!ReadLogits(output, &error))
      throw std::runtime_error(error);
    copy(impl_->frontier.data, std::size_t(c.hidden) * 4);
    std::memcpy(bytes.data() + offset, output.data(), output.size() * 4);
    offset += output.size() * 4;
  } else
    offset += (std::size_t(c.hidden) + c.vocab) * 4;
  for (std::size_t i = 0; i < c.layers.size(); ++i) {
    const auto& state = impl_->states[i];
    if (state.conv.data)
      copy(state.conv.data, std::size_t(c.hidden) * (c.conv_width - 1) * 4);
    else {
      auto size = std::size_t(std::min(impl_->position, state.capacity)) *
                  c.kv_heads[i] * c.head_dim * sizeof(gpu::Half);
      copy(state.k.data, size);
      copy(state.v.data, size);
    }
  }
  return bytes;
}
bool Session::RestoreSnapshot(std::span<const std::uint8_t> bytes,
                              std::string* error) {
  if (npu_) {
    if (error)
      *error = "LFM3 on the NPU does not support snapshots";
    return false;
  }
  try {
    if (hooks_)
      hooks_->BeforeRestore();
    const auto& c = impl_->model->config();
    // Validate the complete header and size before touching the existing state.
    if (bytes.size() < kSnapshotHeaderBytes ||
        ReadWord(bytes, 0) != kSnapshotMagic ||
        ReadWord(bytes, 1) != kSnapshotVersion ||
        ReadWord(bytes, 2) != impl_->context ||
        ReadWord(bytes, 3) > impl_->context || ReadWord(bytes, 4) != c.hidden ||
        ReadWord(bytes, 5) != c.vocab ||
        ReadWord(bytes, 6) != c.layers.size() ||
        ReadWord(bytes, 7) != ConfigSignature(c) ||
        bytes.size() != StateBytes(c, ReadWord(bytes, 3)))
      throw std::invalid_argument("invalid LFM3 snapshot payload");
    const auto position = ReadWord(bytes, 3);
    auto offset = kSnapshotHeaderBytes;
    auto copy = [&](void* destination, std::size_t size) {
      if (size)
        Check(hipMemcpyAsync(destination, bytes.data() + offset, size,
                             hipMemcpyHostToDevice, impl_->stream.value));
      offset += size;
    };
    try {
      Check(hipStreamSynchronize(impl_->stream.value));
      copy(impl_->frontier.data, std::size_t(c.hidden) * 4);
      copy(impl_->logits.data, std::size_t(c.vocab) * 4);
      for (std::size_t i = 0; i < c.layers.size(); ++i) {
        auto& state = impl_->states[i];
        if (state.conv.data)
          copy(state.conv.data, std::size_t(c.hidden) * (c.conv_width - 1) * 4);
        else {
          auto size = std::size_t(std::min(position, state.capacity)) *
                      c.kv_heads[i] * c.head_dim * sizeof(gpu::Half);
          copy(state.k.data, size);
          copy(state.v.data, size);
        }
      }
      Check(hipStreamSynchronize(impl_->stream.value));
    } catch (...) {
      impl_->poisoned = true;
      throw;
    }
    impl_->position = position;
    impl_->logits_ready = position != 0;
    impl_->poisoned = false;
    impl_->RestartDraft();
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
bool Session::DraftReady() const {
  if (!impl_ || !impl_->draft || impl_->poisoned)
    return false;
  // the deferred rows complete the context (Propose injects them)
  const auto& d = *impl_->draft;
  const auto valid = d.st.valid + d.deferred_rows;
  return impl_->position > 0 && valid == impl_->position &&
         valid - d.st.first >= Impl::Draft::kMinContext;
}
std::size_t Session::Propose(std::uint32_t anchor, std::size_t n,
                             std::uint32_t* drafts, float* confidence) {
  if (!DraftReady() || n == 0)
    return 0;
  auto& m = *impl_->model->impl_;
  n = std::min<std::size_t>(n, m.drafter->max_draft());
  std::int32_t out[speculative::Dflash2Drafter::kMaxDraft];
  impl_->FlushDraft();
  std::lock_guard lock(m.draft_mutex);
  const int done = m.drafter->Propose(impl_->stream.value, impl_->draft->st,
                                      std::int32_t(anchor), impl_->position,
                                      int(n), out, confidence);
  for (int i = 0; i < done; ++i)
    drafts[i] = std::uint32_t(out[i]);
  return std::size_t(done);
}
bool Session::Verify(std::span<const std::uint32_t> tokens,
                     std::string* error) {
  try {
    if (!impl_)
      throw std::invalid_argument("LFM3 on the NPU does not draft");
    const auto& c = impl_->model->config();
    if (!impl_->draft || impl_->poisoned || tokens.empty() ||
        tokens.size() > std::size_t(gpu::kVerifyRows) ||
        tokens.size() > impl_->context - impl_->position)
      throw std::invalid_argument("invalid LFM3 verification");
    impl_->FlushDraft();  // the commit injects after the deferred rows
    for (auto t : tokens)
      if (t >= c.vocab)
        throw std::invalid_argument("LFM3 token out of range");
    if (hooks_)
      hooks_->BeforeWrite(impl_->position,
                          impl_->position + std::uint32_t(tokens.size()));
    auto& d = *impl_->draft;
    try {
      impl_->AbandonVerify();
      // The sliding rings' slots these rows overwrite, for the rejected rows.
      gpu::CopyRingSlots(d.swa, int(impl_->position), 0, int(tokens.size()),
                         int(d.swa_capacity), false, impl_->stream.value);
      impl_->Run(tokens, true, {}, nullptr, 0, false, {}, {}, true);
    } catch (...) {
      impl_->poisoned = true;
      throw;
    }
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
void Session::AbandonVerify() noexcept {
  if (!impl_)
    return;
  try {
    impl_->AbandonVerify();
  } catch (...) {
    impl_->poisoned = true;
  }
}
bool Session::VerifyLogits(std::size_t row, std::span<float> logits,
                           std::string* error) const {
  try {
    const auto& c = impl_->model->config();
    if (!impl_->draft || row >= impl_->draft->verify_rows ||
        logits.size() != c.vocab)
      throw std::invalid_argument("invalid LFM3 verification row");
    Check(hipMemcpy(logits.data(),
                    impl_->draft->verify_logits.floats() + row * c.vocab,
                    logits.size_bytes(), hipMemcpyDeviceToHost));
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
bool Session::CommitVerify(std::size_t keep, std::string* error) {
  try {
    auto& im = *impl_;
    const auto& c = im.model->config();
    if (!im.draft || keep == 0 || keep > im.draft->verify_rows)
      throw std::invalid_argument("invalid LFM3 verification commit");
    auto& d = *im.draft;
    const auto n = d.verify_rows;
    const auto s = im.stream.value;
    try {
      for (std::size_t i = 0; i < c.layers.size(); ++i)
        if (c.layers[i] == LayerType::kConvolution)
          gpu::ConvolutionHistoryRows(im.VerifyProjection(i),
                                      im.states[i].conv.floats(), int(keep),
                                      c.hidden, c.conv_width, s);
      gpu::CopyRingSlots(d.swa, int(im.position), int(keep), int(n),
                         int(d.swa_capacity), true, s);
      Check(hipMemcpyAsync(
          im.frontier.data, im.z.floats() + (keep - 1) * c.hidden,
          std::size_t(c.hidden) * 4, hipMemcpyDeviceToDevice, s));
      Check(hipMemcpyAsync(
          im.logits.data, d.verify_logits.floats() + (keep - 1) * c.vocab,
          std::size_t(c.vocab) * 4, hipMemcpyDeviceToDevice, s));
      Check(hipStreamSynchronize(s));
      im.InjectDraft(d.feats.floats(), im.position, keep);
    } catch (...) {
      im.poisoned = true;
      throw;
    }
    im.position += std::uint32_t(keep);
    im.logits_ready = true;
    d.verify_rows = 0;
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}
}  // namespace gufo::models::lfm3
