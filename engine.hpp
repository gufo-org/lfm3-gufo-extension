#ifndef GUFO_MODELS_LFM3_ENGINE_HPP_
#define GUFO_MODELS_LFM3_ENGINE_HPP_
#include <memory>

#include "tokenizer.hpp"
#include "weights.hpp"
namespace gufo::models::lfm3 {
class ContinuationHooks;
class Session;
enum class ContinuationTensor {
  kLogits,
  kFrontier,
  kConvolution,
  kKey,
  kValue,
  // The drafter's pinned rows (Model::DraftPinnedRows) of one drafter layer.
  kDraftKey,
  kDraftValue
};
class Model : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  static constexpr std::uint32_t kModelContext = ~0U;
  // A nonzero session_context (kModelContext: the model's own) allocates
  // the state of the first session of that context while weights load.
  // npu_bundle: when not empty (--npu), the backbone runs on the NPU; empty
  // for the GPU.
  static std::shared_ptr<Model> Load(const std::string& path,
                                     std::string* error = nullptr,
                                     std::uint32_t session_context = 0,
                                     const std::string& npu_bundle = {});
  std::unique_ptr<Session> CreateSession(std::uint32_t context,
                                         std::string* error = nullptr);
  // Attaches a DFlash2 drafter GGUF (LiquidAI's LFM3 DFlash2: five target
  // features, 16-row blocks) before any session exists; GPU models only.
  // Sessions then inject every row they run into the drafter's context.
  bool AttachDrafter(const std::string& path, std::string* error = nullptr);
  bool HasDrafter() const;
  // Pinned rows a session of `context` keeps of the drafter's context (the
  // sequence's first positions; 0 without a drafter), drafter layers, and
  // the bytes of one row of K (or V) of one layer.
  std::size_t DraftPinnedRows(std::uint32_t context) const;
  int DraftLayers() const;
  std::size_t DraftRowBytes() const;
  // Most proposals one verification takes (the drafter's block - 1).
  std::size_t MaxDraft() const;
  const Config& config() const;
  const Tokenizer& tokenizer() const;
  // The backbone runs on the XDNA NPU (npu/engine.hpp) when Load gets an NPU
  // bundle: sessions take tokens and embedding rows on the host, keep no
  // continuation rows, support no snapshots or decision models, and
  // DeviceStream is null.
  bool OnNpu() const;

private:
  Model();
  struct Impl;
  std::unique_ptr<Impl> impl_;
  friend class Session;
};
class Session {
public:
  static constexpr std::size_t kPrefillChunk = 512;
  static constexpr std::size_t kMaxBatch = 8;
  // Rows of one Verify: the anchor and up to Model::MaxDraft() proposals.
  static constexpr std::size_t kMaxVerifyRows = 16;
  ~Session();
  // d1 complete prompt: full attention is bidirectional, while
  // convolution and sliding attention remain causal. Starts from empty state.
  // Embeddings, when supplied, replace every input row (host floats).
  bool ForwardDecision(std::span<const std::uint32_t> tokens,
                       std::span<const float> embeddings,
                       std::span<float> logits, std::string* error = nullptr);
  // Packed d1: -1 marks state rows; positive IDs mark question groups.
  // Full-attention state rows see all rows; question rows see the state and
  // their own group. Empty groups means one bidirectional prompt. Projects
  // only positions through vocabulary (empty vocabulary means every token).
  // logits is [positions.size()][vocabulary.size() or config.vocab].
  bool ForwardDecision(std::span<const std::uint32_t> tokens,
                       std::span<const float> embeddings,
                       std::span<const std::int32_t> groups,
                       std::span<const std::uint32_t> positions,
                       std::span<const std::uint32_t> vocabulary,
                       std::span<float> logits, std::string* error = nullptr);
  // One d1 prompt of ForwardDecisions: rows consecutive input rows, its
  // groups (as above; empty for one bidirectional prompt) and answer
  // positions within the prompt.
  struct DecisionPrompt {
    std::size_t rows;
    std::span<const std::int32_t> groups;
    std::span<const std::uint32_t> positions;
  };
  // Independent d1 prompts, side by side in tokens/embeddings, in one pass
  // (at most the session context rows): each starts from empty state at
  // position 0 and matches its own ForwardDecision. logits is
  // [all positions][vocabulary.size() or config.vocab], in prompt order.
  bool ForwardDecisions(std::span<const std::uint32_t> tokens,
                        std::span<const float> embeddings,
                        std::span<const DecisionPrompt> prompts,
                        std::span<const std::uint32_t> vocabulary,
                        std::span<float> logits, std::string* error = nullptr);
  // Hint that `token` is the next one advanced: on the NPU its decode starts
  // now, so host work overlaps the NPU. Correct whatever is advanced next.
  void Speculate(std::uint32_t token);
  // Advances text tokens and optionally returns the final logits.
  // State is session-owned; device weights are shared by sessions.
  bool Forward(std::span<const std::uint32_t> tokens,
               std::span<float> logits = {}, std::string* error = nullptr);
  // One token per independent session, sharing dense projections across rows.
  static bool ForwardBatch(std::span<Session* const> sessions,
                           std::span<const std::uint32_t> tokens,
                           std::span<std::span<float>> logits,
                           std::string* error = nullptr);
  // One row per independent session, sharing dense projections across rows:
  // rows[i], when set, is session i's input embedding in device memory
  // (ready before the call), otherwise tokens[i] is. Logits are computed
  // only when requested; DeviceHidden of every session is updated.
  static bool ForwardBatchInputs(std::span<Session* const> sessions,
                                 std::span<const std::uint32_t> tokens,
                                 std::span<const float* const> rows,
                                 bool logits, std::string* error = nullptr);
  // Advances rows of input embeddings (hidden floats per row) instead of
  // token IDs. Rows live in host memory, or in device memory on this
  // session's stream when on_device is set.
  bool ForwardEmbeddings(std::span<const float> rows, bool on_device = false,
                         std::span<float> logits = {},
                         std::string* error = nullptr);
  // A run of inputs: token IDs, or rows of input embeddings (hidden floats
  // each) in host memory.
  struct Input {
    std::span<const std::uint32_t> tokens;
    std::span<const float> rows;
  };
  // Advances runs of tokens and embedding rows in order. Adjacent runs share
  // their passes (kPrefillChunk rows each), so a prompt mixing text and
  // embeddings reads the weights once per pass rather than once per run.
  bool ForwardInputs(std::span<const Input> inputs,
                     std::span<float> logits = {},
                     std::string* error = nullptr);
  // Final-normed hidden state of the last advanced row (hidden floats).
  bool ReadHidden(std::span<float> hidden, std::string* error = nullptr) const;
  // Device copy of the same hidden state, valid until the next forward.
  const float* DeviceHidden() const;
  void* DeviceStream() const;
  bool Reset(std::string* error = nullptr);
  std::uint32_t Position() const;
  // Payloads are compact, immutable host bytes. Persistent callers must bind
  // them to an artifact identity as well as this versioned state layout.
  std::size_t SnapshotBytes() const;
  std::vector<std::uint8_t> SaveSnapshot() const;
  bool RestoreSnapshot(std::span<const std::uint8_t> payload,
                       std::string* error = nullptr);
  bool ReadLogits(std::span<float> logits, std::string* error = nullptr) const;

  // Speculative decoding with the model's drafter (GPU sessions).
  // Whether Propose can draft at the frontier (the context is injected, at
  // least 32 positions of it).
  bool DraftReady() const;
  // Up to n greedy proposals after anchor, the token the next forward takes
  // at Position(), and optionally each one's draft probability; returns how
  // many.
  std::size_t Propose(std::uint32_t anchor, std::size_t n,
                      std::uint32_t* drafts, float* confidence = nullptr);
  // Runs tokens (the anchor and proposals, at most MaxDraft() + 1) from
  // Position() like one-token forwards, without moving the frontier:
  // VerifyLogits(row) are then the logits after tokens[0..row], bit for bit
  // a one-token decode's. CommitVerify(keep) keeps the first keep rows
  // (1 <= keep <= tokens.size()): their state, the drafter's context, and
  // row keep - 1's logits and hidden state as the frontier's.
  bool Verify(std::span<const std::uint32_t> tokens,
              std::string* error = nullptr);
  bool VerifyLogits(std::size_t row, std::span<float> logits,
                    std::string* error = nullptr) const;
  bool CommitVerify(std::size_t keep, std::string* error = nullptr);
  // Drops a verification that will not be committed: the sliding rings get
  // back the slots it overwrote. Forward, Verify and the batch paths drop a
  // pending one themselves; a failure poisons the session.
  void AbandonVerify() noexcept;

  // Continuation components. A session with hooks is owned by the cache
  // adapter, which reads device state directly instead of through a snapshot.
  void SetContinuationHooks(ContinuationHooks* hooks);
  void* ContinuationData(ContinuationTensor tensor,
                         std::size_t layer = 0) const;
  std::uint32_t RingCapacity(std::size_t layer) const;
  // False after a device error, until Reset.
  bool IsCoherent() const;
  // Completes the frontier's logits on this session's stream.
  void PrepareLogits();
  void BeginRestore();
  // pinned: the drafter's pinned rows the restore loaded (positions
  // [0, pinned); 0 when it has none).
  void FinishRestore(std::uint32_t position, std::uint32_t pinned = 0);
  // Positions of the drafter's pinned rows that hold this sequence's rows
  // (a checkpoint keeps them; 0 without drafting).
  std::uint32_t DraftPinned() const;

private:
  bool NpuDecisions(std::span<const std::uint32_t> tokens,
                    std::span<const float> embeddings,
                    std::span<const DecisionPrompt> prompts,
                    std::span<const std::uint32_t> vocabulary,
                    std::span<float> logits, std::string* error);
  struct Impl;
  std::unique_ptr<Impl> impl_;
  struct Npu;
  std::unique_ptr<Npu> npu_;
  ContinuationHooks* hooks_{};
  Session(std::shared_ptr<Model> model, std::uint32_t context);
  friend class Model;
};
}  // namespace gufo::models::lfm3
#endif
