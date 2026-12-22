#include "runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/sha256.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "continuation_adapter.hpp"
#include "draft_policy.hpp"
#include "npu/bundle.hpp"
#include "vl/prompt.hpp"

namespace gufo::models::lfm3 {
namespace {
using namespace gufo::ext;

struct ImageContext final : TextPromptContext {
  lfm3_vl::Prompt prompt;
};

// LiquidAI's general recommendation (chat, tools, agents, coding), as in
// the official generation_config.json, for either thinking mode.
sampling::TextSamplingDefaults SamplingDefaults() {
  const sampling::TextSamplingValues values{
      .temperature = 0.1F, .top_k = 50, .repeat_penalty = 1.1F};
  return {values, values, values};
}

class State final : public TextRunnerState {
public:
  State(Session& session, cache::Adapter& adapter, cache::Slot& slot,
        std::size_t vocabulary)
      : session(&session),
        logits(vocabulary),
        adapter_(&adapter),
        slot_(&slot) {}
  Session* session;
  std::vector<float> logits;
  bool logits_ready{};
  std::shared_ptr<const ImageContext> input;
  std::vector<std::vector<float>> image_rows;
  // A selection a draft cycle drew after its last kept row: the next token,
  // not advanced yet (SelectNext returns it).
  std::optional<TextDecodeSelection> pending;
  std::uint32_t pending_position{};  // the frontier it follows
  DraftCalibration calibration;      // the request's draft acceptance
  DraftYield yield;
  DraftCosts costs;  // the request's measured step costs
  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    logits_ready = false;
    pending.reset();
  }

private:
  cache::Adapter* adapter_;
  cache::Slot* slot_;
};

State& Get(TextRunnerState& state) {
  return dynamic_cast<State&>(state);
}
const State& Get(const TextRunnerState& state) {
  return dynamic_cast<const State&>(state);
}
void Require(bool ok, const std::string& error) {
  if (!ok)
    throw std::runtime_error(error);
}

class Runner final : public HipTextModelRunner {
public:
  Runner(std::shared_ptr<Model> model, std::uint32_t context,
         std::string artifact_fingerprint,
         std::shared_ptr<lfm3_vl::Vision> vision)
      : model_(std::move(model)),
        vision_(std::move(vision)),
        context_(context) {
    if (!artifact_fingerprint.empty()) {
      if (artifact_fingerprint.size() != 64 ||
          artifact_fingerprint.find_first_not_of("0123456789abcdef") !=
              std::string::npos)
        throw std::invalid_argument("invalid LFM3 artifact fingerprint");
      auto identity =
          "schema=gufo-text-continuation-v2\nmodel_kind=lfm3\nartifact_id=" +
          std::string(core::kGgufIdentityScheme) + ':' + artifact_fingerprint +
          "\nstate_abi=lfm3-fp32-v2\npayload_layout=lfm3-fp32-compact-v1\n" +
          "tokenizer=lfm2-byte-bpe-v2-gguf-controls\nchat_template=lfm3-native-"
          "v2\n" +
          "numerics=fixed-point-three-digit-v1-wave32-attention-v1\ncontext_"
          "tokens=" +
          std::to_string(context_) +
          "\nposition_policy=absolute-ring-v1\nadapters=none\n";
      if (vision_)
        identity += "vision=lfm3-vl-image-v1:" + vision_->Identity() + "\n";
      // A drafter's pinned rows add a private component, so a disk cache
      // written with them is another layout than one written without.
      if (const auto pinned = model_->DraftPinnedRows(context_))
        identity += "draft_pinned=dflash2-rows-v1:" + std::to_string(pinned) +
                    "x" + std::to_string(model_->DraftRowBytes()) + "\n";
      component_identity_.assign(identity.begin(), identity.end());
    } else {
      // Without a file fingerprint the loaded model is the identity; durable
      // caches require the validated artifact identity above.
      std::ostringstream identity;
      identity << "schema=gufo-process-text-continuation-v1\nmodel_instance="
               << model_.get() << "\ncontext_tokens=" << context_ << '\n';
      const auto canonical = identity.str();
      component_identity_.assign(canonical.begin(), canonical.end());
    }
  }
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t) const override {
    return hip::CreateHipComponentCacheResources(
        std::make_unique<ContinuationAdapter>(model_, context_,
                                              component_identity_),
        ledger,
        {[] { return HostSnapshotCeilingBytes(); }, [](std::string_view) {},
         [](std::string_view) {}});
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& lfm3 = dynamic_cast<ContinuationAdapter&>(adapter);
    return std::make_unique<State>(lfm3.GetSession(slot), adapter, slot,
                                   model_->config().vocab);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t) const override {
    // The frontier changed under this state; read its logits on demand.
    Get(state).logits_ready = false;
    Get(state).pending.reset();
  }
  TextRunnerDescriptor Descriptor() const override {
    return {.model_id = vision_ ? "LFM3-VL-2B" : "LFM3-1.7B",
            .state_abi = "lfm3-fp32-v2",
            .max_context = context_,
            .capabilities = {.supports_vision = vision_ != nullptr,
                             .incremental_prefill = true,
                             .final_token_advance_required = true,
                             .incremental_text_is_exact = true,
                             // DFlash2 drafting (--dflash-model): a step
                             // verifies the drafter's proposals.
                             .multi_token_decode = model_->HasDrafter(),
                             // The NPU engine keeps its rows private: no
                             // cache captures or restores.
                             .prefix_reuse = !model_->OnNpu(),
                             .partial_prefill_retention = !model_->OnNpu()},
            .sampling_defaults = SamplingDefaults(),
            // Each prefill pass is the engine's 512-row workspace, the
            // host's decode-active budget. A pass that short gets one layer
            // group from the host, so passes run unsplit beside decoders.
            .scheduling = TextSchedulingProfile{
                // The NPU engine prefills up to 4096 rows per call.
                .pass_tokens = model_->OnNpu() ? 4096 : Session::kPrefillChunk,
                .max_layer_groups = 1,
                .max_yield_decode_width = Session::kMaxBatch}};
  }
  TextRunnerResourceClaim ResourceClaim() const override {
    return {.resident_weights_bytes = 0,
            .state_capacity_bytes = 0,
            .per_request_state_bytes = 0,
            .temporary_scratch_bytes = 0,
            .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
            .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes()};
  }
  std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        VocabularySize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              std::string(model_->tokenizer().Piece(id)),
              model_->tokenizer().IsStop(id)};
        });
  }
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>", "<tool_call>"}};
  }
  std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{{TextExecutionPlanKind::kSerial, 1}};
    for (std::size_t width = 2; width <= Session::kMaxBatch; ++width)
      plans.push_back({TextExecutionPlanKind::kBatched, width});
    return plans;
  }
  std::uint32_t VocabularySize() const override {
    return model_->config().vocab;
  }
  std::vector<TextRunnerToken> Tokenize(std::string_view text) const override {
    return model_->tokenizer().Encode(text, false);
  }
  std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    return model_->tokenizer().Encode(text);
  }
  std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    if (vision_)
      return std::nullopt;
    return RenderChat(request.messages, Tools(request), request.reasoning);
  }
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (vision_)
      return lfm3_vl::Prepare(model_->tokenizer(), request.messages,
                              Tools(request), request.reasoning, context_)
          .tokens;
    return EncodeChat(model_->tokenizer(), request.messages, Tools(request),
                      request.reasoning);
  }
  std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (vision_)
      return PrepareImagePrompt(request);
    auto tokens = RenderAndTokenize(request);
    if (!tokens)
      return std::nullopt;
    // Keep the history before the mutable assistant opening (a client that
    // discards a cancelled reply appends a new user turn there), or before
    // replaceable per-turn agent context.
    const auto history =
        EncodeStableHistory(model_->tokenizer(), request.messages,
                            Tools(request), request.reasoning);
    if (history.size() > tokens->size() ||
        !std::equal(history.begin(), history.end(), tokens->begin()))
      throw std::logic_error("LFM3 history is not a prompt prefix");
    return TextPreparedPrompt{std::move(*tokens), {}, history.size()};
  }
  std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    if (vision_)
      return lfm3_vl::Prepare(model_->tokenizer(), request.messages,
                              Tools(request), request.reasoning,
                              model_->config().context)
          .tokens.size();
    return TextModelRunner::CountPromptTokens(request);
  }
  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& s = Get(state);
    s.input = std::dynamic_pointer_cast<const ImageContext>(context);
    if (context && (!vision_ || !s.input))
      throw std::invalid_argument("invalid LFM3-VL prompt context");
    s.image_rows.clear();
    if (s.input)
      s.image_rows.resize(s.input->prompt.images.size());
    s.pending.reset();
  }
  ext::InitialOutputState InitialOutputState(
      const ChatRequest& r) const override {
    return ThinkingEnabled(r.reasoning) ? ext::InitialOutputState::kReasoning
                                        : ext::InitialOutputState::kContent;
  }
  std::string Decode(std::span<const TextRunnerToken> tokens) const override {
    return model_->tokenizer().Decode(tokens);
  }
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t max_input_tokens) const override {
    auto& s = Get(state);
    if (offset != s.session->Position() || offset >= prompt.size())
      throw std::logic_error("LFM3 prefill frontier mismatch");
    s.pending.reset();
    auto count = std::min<std::size_t>(
        {model_->OnNpu() ? std::size_t(4096) : Session::kPrefillChunk,
         max_input_tokens, prompt.size() - offset});
    if (!count)
      throw std::invalid_argument("LFM3 prefill budget must be positive");
    std::string error;
    bool visual = false;
    if (s.input)
      for (std::size_t i = 0; i < s.input->prompt.images.size(); ++i) {
        const auto& image = s.input->prompt.images[i];
        const auto rows =
            std::size_t(image.picture.height) * image.picture.width / 4;
        if (offset < image.offset) {
          count = std::min(count, image.offset - offset);
          break;
        }
        if (offset >= image.offset + rows)
          continue;
        if (s.image_rows[i].empty())
          s.image_rows[i] = vision_->Encode(image.picture);
        count = std::min(count, image.offset + rows - offset);
        const auto hidden = model_->config().hidden;
        Require(
            s.session->ForwardEmbeddings(
                std::span(s.image_rows[i])
                    .subspan((offset - image.offset) * hidden, count * hidden),
                false,
                offset + count == prompt.size() ? std::span(s.logits)
                                                : std::span<float>{},
                &error),
            error);
        visual = true;
        break;
      }
    if (!visual)
      Require(s.session->Forward(prompt.subspan(offset, count),
                                 offset + count == prompt.size()
                                     ? std::span(s.logits)
                                     : std::span<float>{},
                                 &error),
              error);
    s.logits_ready = offset + count == prompt.size();
    return {count, s.logits_ready};
  }
  TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& s = Get(state);
    if (s.pending) {  // a draft cycle drew it already
      auto selection = std::move(*s.pending);
      s.pending.reset();
      if (s.pending_position == s.session->Position())
        return selection;
    }
    if (!s.logits_ready) {
      std::string error;
      Require(s.session->ReadLogits(s.logits, &error), error);
      s.logits_ready = true;
    }
    return Select(s.logits, state, sampler);
  }
  // The token SelectNext selects from these logits.
  TextDecodeSelection Select(std::span<const float> logits,
                             TextRunnerState& state,
                             sampling::SamplerState& sampler) const {
    auto& s = Get(state);
    auto token = sampler.Sample(logits);
    const bool stop = state.stop_at_eos() && model_->tokenizer().IsStop(token);
    // On the NPU the token's decode starts now; logprobs and streaming overlap
    // it.
    if (!stop && model_->OnNpu())
      s.session->Speculate(token);
    auto logprobs =
        sampling::CollectLogprobs(logits, token, sampler.config().logprobs);
    if (stop)
      return {.stop = true,
              .token = token,
              .piece = {},
              .logprobs = std::move(logprobs)};
    return {.stop = false,
            .token = token,
            .piece = std::string(model_->tokenizer().Piece(token)),
            .logprobs = std::move(logprobs)};
  }
  // A draft cycle: the anchor (the pending selection, or one from the
  // frontier's logits), the drafter's proposals after it, and one
  // verification of both. Each verified row's token is selected exactly as
  // SelectNext would select it after the rows before it (same logits, the
  // request's sampler), and proposals are kept while they equal it; the
  // first selection that differs, or follows the last proposal, is the next
  // anchor. Outputs therefore equal one-token decoding for any sampler.
  TextDecodeStep DecodeStep(TextRunnerState& state, std::size_t max_tokens,
                            sampling::SamplerState& sampler) const override {
    if (!model_->HasDrafter())
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    TextDecodeStep step;
    if (max_tokens == 0)
      return step;
    auto& s = Get(state);
    sampling::SamplerState working(sampler);
    // Steps are timed from here: a cycle's anchor selection as a plain step's.
    using Clock = std::chrono::steady_clock;
    const auto step_start = Clock::now();
    auto anchor = SelectNext(state, working);
    if (anchor.stop) {
      step.stop = true;
      step.terminal_logprobs = std::move(anchor.logprobs);
      sampler.CopyDrawStateFrom(working);
      return step;
    }
    const auto a = anchor.token;
    working.Accept(a);
    step.selections.push_back(std::move(anchor));
    // Room for the anchor and its proposals in the context and the request.
    const auto position = s.session->Position();
    const std::size_t room = context_ - position;
    std::size_t width =
        std::min({model_->MaxDraft(), max_tokens - 1, room ? room - 1 : 0});
    std::uint32_t rows[Session::kMaxVerifyRows] = {a};
    float confidence[Session::kMaxVerifyRows] = {};
    std::size_t drafted = 0;
    const auto ms = [](Clock::time_point since) {
      return std::chrono::duration<double, std::milli>(Clock::now() - since)
          .count();
    };
    double draft_ms = 0;
    // a plain step now and then times one-token decoding at this depth
    if (width && !s.costs.NeedsPlain(position) && s.session->DraftReady() &&
        !s.yield.Paused()) {
      const auto t = Clock::now();
      drafted = s.session->Propose(a, width, rows + 1, confidence);
      draft_ms = ms(t);
      width = ChooseDraftWidth(confidence, drafted, s.calibration, s.costs);
    } else
      width = 0;
    std::string error;
    if (width == 0) {
      if (drafted)  // drafted, but no width pays
        s.yield.Observe(1, s.costs.Draft() + 1);
      Require(s.session->Forward(std::span(&rows[0], 1), s.logits, &error),
              error);
      if (!drafted)
        s.costs.Plain(ms(step_start));
      s.logits_ready = true;
      sampler.CopyDrawStateFrom(working);
      return step;
    }
    Require(s.session->Verify(std::span(rows, width + 1), &error), error);
    std::vector<float> row(model_->config().vocab);
    std::size_t keep = 1;
    std::optional<TextDecodeSelection> next;
    try {
      for (std::size_t j = 0; j <= width; ++j) {
        Require(s.session->VerifyLogits(j, row, &error), error);
        auto selection = Select(row, state, working);
        if (j < width && !selection.stop && selection.token == rows[j + 1]) {
          working.Accept(selection.token);
          step.selections.push_back(std::move(selection));
          ++keep;
          continue;
        }
        next = std::move(selection);
        break;
      }
    } catch (...) {
      s.session->AbandonVerify();
      throw;
    }
    Require(s.session->CommitVerify(keep, &error), error);
    for (std::size_t j = 0; j < std::min(keep, width); ++j)
      s.calibration.Observe(confidence[j], j + 1 < keep);
    // The frontier's logits: the last kept row's.
    Require(s.session->ReadLogits(s.logits, &error), error);
    const double cycle_ms = ms(step_start);
    s.costs.Cycle(width + 1, cycle_ms - draft_ms);
    s.yield.Observe(keep, s.costs.Draft() + s.costs.Verify(width + 1));
    s.logits_ready = true;
    if (next) {
      s.pending = std::move(next);
      s.pending_position = s.session->Position();
    }
    step.draft_rounds = 1;
    step.draft_tokens = width;
    step.draft_accepted_tokens = keep - 1;
    sampler.CopyDrawStateFrom(working);
    return step;
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = Get(state);
    std::string error;
    Require(s.session->Forward(std::span(&token, 1), s.logits, &error), error);
    s.logits_ready = true;
  }
  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2) {
      TextModelRunner::AdvanceBatch(advances);
      return;
    }
    std::vector<Session*> sessions;
    std::vector<std::uint32_t> tokens;
    std::vector<std::span<float>> outputs;
    for (const auto& advance : advances) {
      auto& state = Get(advance.state.get());
      sessions.push_back(state.session);
      tokens.push_back(advance.token);
      outputs.emplace_back(state.logits);
    }
    std::string error;
    Require(Session::ForwardBatch(sessions, tokens, outputs, &error), error);
    for (const auto& advance : advances)
      Get(advance.state.get()).logits_ready = true;
  }
  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    return Get(state).session->Position();
  }

private:
  // Images extend the cache identity at their first token, with the
  // projector identity, placement, grid and processed pixels.
  std::optional<TextPreparedPrompt> PrepareImagePrompt(
      const ChatRequest& request) const {
    auto context = std::make_shared<ImageContext>();
    context->prompt =
        lfm3_vl::Prepare(model_->tokenizer(), request.messages, Tools(request),
                         request.reasoning, context_);
    crypto::Sha256Hasher hash;
    const auto& identity = vision_->Identity();
    hash.Update({reinterpret_cast<const std::uint8_t*>(identity.data()),
                 identity.size()});
    for (const auto& image : context->prompt.images) {
      context->cache_prefixes.push_back(
          {image.offset, context->cache_identity});
      const std::uint64_t geometry[] = {image.offset,
                                        std::uint64_t(image.picture.height),
                                        std::uint64_t(image.picture.width)};
      hash.Update(
          {reinterpret_cast<const std::uint8_t*>(geometry), sizeof(geometry)});
      const auto& patches = image.picture.patches;
      hash.Update({reinterpret_cast<const std::uint8_t*>(patches.data()),
                   patches.size() * sizeof(float)});
      const auto digest = hash.Digest();
      context->cache_identity.assign(digest.begin(), digest.end());
    }
    const auto stable = context->prompt.stable_prefix;
    auto tokens = context->prompt.tokens;
    return TextPreparedPrompt{std::move(tokens), std::move(context), stable};
  }
  static std::span<const ChatTool> Tools(const ChatRequest& r) {
    return r.tool_choice == ChatRequest::ToolChoice::kNone
               ? std::span<const ChatTool>{}
               : r.tools;
  }

  std::shared_ptr<Model> model_;
  std::shared_ptr<lfm3_vl::Vision> vision_;
  std::uint32_t context_;
  cache::Identity component_identity_;
};
}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateLfm3Runner(
    std::shared_ptr<Model> model, std::uint32_t context,
    std::string artifact_fingerprint, std::shared_ptr<lfm3_vl::Vision> vision) {
  return std::make_shared<Runner>(std::move(model), context,
                                  std::move(artifact_fingerprint),
                                  std::move(vision));
}

std::shared_ptr<ext::TextModelRunner> CreateLfm3TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const bool dflash2 =
      options.speculative.backend == ext::TextSpeculativeBackend::kDFlash;
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      !dflash2) {
    if (error)
      *error = "LFM3: the speculative backend is dflash2";
    return nullptr;
  }
  if (dflash2 && options.speculative.draft_model_path.empty()) {
    if (error)
      *error = "LFM3: DFlash2 needs --dflash-model";
    return nullptr;
  }
  std::string bundle;
  try {
    bundle = npu::SelectedBundle(options.provider_options, options.model_path);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
  // The projector streams from disk beside the backbone.
  auto loading_vision =
      std::async(std::launch::async, lfm3_vl::LoadMatchingVision,
                 options.model_path, options.vision_model_path, bundle);
  auto model = Model::Load(
      options.model_path, error,
      options.max_context ? options.max_context : Model::kModelContext, bundle);
  std::shared_ptr<lfm3_vl::Vision> vision;
  try {
    vision = loading_vision.get();
    if (!model)
      return nullptr;
  } catch (const std::exception& e) {
    if (!model)
      return nullptr;
    if (error)
      *error = e.what();
    return nullptr;
  }
  if (dflash2 && model->OnNpu()) {
    if (error)
      *error = "LFM3: DFlash2 drafting runs on the GPU, not with --npu";
    return nullptr;
  }
  if (dflash2 &&
      !model->AttachDrafter(options.speculative.draft_model_path, error))
    return nullptr;
  std::uint32_t max_context = options.max_context;
  if (max_context == 0)
    max_context = model->config().context;
  if (max_context < 2 || max_context > model->config().context) {
    if (error)
      *error = "HTTP context exceeds the loaded LFM3 model context";
    return nullptr;
  }
  std::string model_fingerprint = options.disk_cache.model_artifact_fingerprint;
  if (!options.disk_cache.directory.empty() && model_fingerprint.empty()) {
    try {
      std::shared_ptr<const core::GgufReader> reader = options.reader;
      if (!reader) {
        auto opened = core::GgufReader::OpenFile(options.model_path, error);
        if (!opened)
          return nullptr;
        reader = std::move(opened);
      }
      model_fingerprint = core::GgufIdentityHex(*reader);
    } catch (const std::exception& e) {
      if (error)
        *error =
            std::string("LFM3 disk cache fingerprinting failed: ") + e.what();
      return nullptr;
    }
  }
  try {
    return CreateLfm3Runner(std::move(model), max_context,
                            std::move(model_fingerprint), std::move(vision));
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::lfm3
