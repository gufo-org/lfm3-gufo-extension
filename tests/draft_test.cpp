// DFlash2 drafting against one-token decoding (GPU).
//
//   lfm3_draft_test MODEL.gguf DRAFT.gguf
//
// 1. A reference session decodes kTokens greedy tokens one at a time after a
//    prompt longer than the sliding window, and must stay within rounding of
//    a session of the same weights loaded without a drafter (feature capture
//    keeps more prompt rows), with the same argmax. Another replays the tokens
//    through Session::Verify in steps of 2 to 16 rows whose proposals are the
//    reference tokens with one corrupted per step (every fourth step none),
//    and keeps the rows up to it (CommitVerify; all rows when none is
//    corrupted). The steps cross a sliding-ring wrap. Every kept row's
//    logits, and those of a one-token decode after the last commit, must
//    equal the reference's bit for bit: the convolution history and the
//    sliding rings roll back exactly.
// 2. Greedy drafting (Propose, Verify, CommitVerify) of a chat prompt must
//    produce plain decoding's tokens and keep some of the proposals.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../engine.hpp"
namespace l = gufo::models::lfm3;
namespace {
int failures = 0;
void Require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}
void Expect(bool ok, const std::string& message) {
  if (!ok) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}
std::uint32_t Argmax(const std::vector<float>& x) {
  return std::uint32_t(std::max_element(x.begin(), x.end()) - x.begin());
}
bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}
float MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float d = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    d = std::max(d, std::abs(a[i] - b[i]));
  return d;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 && !(argc == 4 && std::string(argv[3]) == "--timing")) {
    std::cerr << "usage: lfm3_draft_test MODEL.gguf DRAFT.gguf [--timing]\n";
    return 2;
  }
  try {
    std::string error;
    auto m = l::Model::Load(argv[1], &error);
    Require(bool(m), error);
    Require(m->AttachDrafter(argv[2], &error), error);
    const auto vocab = m->config().vocab;
    const auto& tok = m->tokenizer();
    std::string text;
    for (int i = 0; text.size() < 2400; ++i)
      text += "Entry " + std::to_string(i) +
              ": the river lock gates were inspected, and the seals were "
              "replaced where they leaked. ";
    auto prompt = tok.Encode(text);
    std::cerr << "prompt " << prompt.size() << " tokens (window "
              << m->config().window << ")\n";

    // 1. Verification against one-token decoding. The tokens run past the
    // next multiple of the sliding ring's capacity.
    const std::size_t ring = m->config().window;
    const std::size_t kTokens =
        (prompt.size() / ring + 1) * ring + 32 - prompt.size();
    auto ref = m->CreateSession(4096, &error);
    auto ver = m->CreateSession(4096, &error);
    Require(ref && ver, error);
    std::vector<float> logits(vocab), row(vocab), plain_logits(vocab);
    {
      // The same weights without a drafter. Feature capture keeps the
      // trailing layers' prompt rows, whose kernels then run more rows, so
      // the logits may differ in their last bits (as batched and serial
      // logits do), never more and never in their argmax.
      auto m0 = l::Model::Load(argv[1], &error);
      Require(bool(m0), error);
      auto s0 = m0->CreateSession(4096, &error);
      Require(bool(s0), error);
      Require(s0->Forward(prompt, plain_logits, &error), error);
      Require(ref->Forward(prompt, logits, &error), error);
      float worst = MaxDiff(logits, plain_logits);
      std::size_t argmax_differ = Argmax(logits) != Argmax(plain_logits);
      for (std::size_t i = 0; i < 32; ++i) {
        const auto t = Argmax(plain_logits);
        Require(ref->Forward(std::span(&t, 1), logits, &error), error);
        Require(s0->Forward(std::span(&t, 1), plain_logits, &error), error);
        worst = std::max(worst, MaxDiff(logits, plain_logits));
        argmax_differ += Argmax(logits) != Argmax(plain_logits);
      }
      std::cerr << "with/without drafter: 33 rows, max |diff| " << worst << ", "
                << argmax_differ << " argmax differ\n";
      Expect(worst < 0.02f && argmax_differ == 0,
             "attaching the drafter changes logits");
      Require(ref->Reset(&error), error);
    }
    Require(ref->Forward(prompt, logits, &error), error);
    Require(ver->Forward(prompt, {}, &error), error);
    std::vector<std::uint32_t> tokens;
    std::vector<std::vector<float>> expected;  // after tokens[0..i]
    for (std::size_t i = 0; i < kTokens + 1; ++i) {
      tokens.push_back(Argmax(logits));
      Require(ref->Forward(std::span(&tokens.back(), 1), logits, &error),
              error);
      expected.push_back(logits);
    }
    std::size_t at = 0, steps = 0, rows_checked = 0, mismatched = 0;
    std::size_t full = 0, wrapped = 0;
    for (std::size_t width = 2; at + 1 < kTokens; ++steps) {
      const std::size_t n = std::min(width, kTokens - at);
      std::vector<std::uint32_t> rows(tokens.begin() + long(at),
                                      tokens.begin() + long(at + n));
      // corrupt one proposal (not the anchor), or none: keep every row
      std::size_t bad = n;
      if (steps % 4 != 3) {
        bad = 1 + steps % (n - 1);
        rows[bad] = (rows[bad] + 1) % vocab;
      } else
        ++full;
      const auto first = prompt.size() + at;
      wrapped += first / ring != (first + n - 1) / ring;
      Require(ver->Verify(rows, &error), error);
      for (std::size_t j = 0; j < bad; ++j) {
        Require(ver->VerifyLogits(j, row, &error), error);
        ++rows_checked;
        mismatched += !Same(row, expected[at + j]);
      }
      Require(ver->CommitVerify(bad, &error), error);
      at += bad;
      Expect(ver->Position() == ref->Position() - (kTokens + 1 - at),
             "position after commit");
      width = width == l::Session::kMaxVerifyRows ? 2 : width + 1;
    }
    std::cerr << "verify: " << steps << " steps (" << full << " keeping every "
              << "row, " << wrapped << " across a ring wrap), " << rows_checked
              << " rows, " << mismatched << " mismatched\n";
    Expect(full > 0 && wrapped > 0, "verification steps miss a case");
    Expect(mismatched == 0, "verified rows differ from one-token decoding");
    // the frontier after the commits, then one-token decodes from there
    Require(ver->ReadLogits(row, &error), error);
    Expect(Same(row, expected[at - 1]), "frontier logits after commit");
    std::size_t decoded_mismatch = 0;
    for (; at < kTokens + 1; ++at) {
      Require(ver->Forward(std::span(&tokens[at], 1), row, &error), error);
      decoded_mismatch += !Same(row, expected[at]);
    }
    std::cerr << "decode after commits: " << decoded_mismatch
              << " mismatched\n";
    Expect(decoded_mismatch == 0, "decoding after commits differs");

    // 2. Greedy drafting equals plain decoding.
    const auto chat = tok.Encode(
        "<|startoftext|><|im_start|>user\nWrite a Python function that "
        "returns the n-th Fibonacci number iteratively.<|im_end|>\n"
        "<|im_start|>assistant\n");
    constexpr std::size_t kChat = 160;
    auto plain = m->CreateSession(4096, &error);
    auto spec = m->CreateSession(4096, &error);
    Require(plain && spec, error);
    Require(plain->Forward(chat, logits, &error), error);
    std::vector<std::uint32_t> want;
    for (std::size_t i = 0; i < kChat; ++i) {
      want.push_back(Argmax(logits));
      Require(plain->Forward(std::span(&want.back(), 1), logits, &error),
              error);
    }
    std::vector<float> front(vocab);
    Require(spec->Forward(chat, front, &error), error);
    std::vector<std::uint32_t> got;
    std::size_t proposed = 0, accepted = 0, rounds = 0;
    while (got.size() < kChat) {
      const auto anchor = Argmax(front);
      std::uint32_t rows[l::Session::kMaxVerifyRows] = {anchor};
      const std::size_t room = kChat - got.size() - 1;
      const std::size_t n =
          spec->Propose(anchor, std::min(room, m->MaxDraft()), rows + 1);
      Require(spec->Verify(std::span(rows, n + 1), &error), error);
      std::size_t keep = 1;
      got.push_back(anchor);
      for (std::size_t j = 0; j < n; ++j) {
        Require(spec->VerifyLogits(j, row, &error), error);
        if (Argmax(row) != rows[j + 1])
          break;
        got.push_back(rows[j + 1]);
        ++keep;
      }
      Require(spec->CommitVerify(keep, &error), error);
      Require(spec->ReadLogits(front, &error), error);
      proposed += n;
      accepted += keep - 1;
      ++rounds;
    }
    got.resize(kChat);
    const auto equal = std::mismatch(got.begin(), got.end(), want.begin());
    std::cerr << "draft: " << kChat << " tokens, "
              << (equal.first - got.begin()) << " equal to plain decoding, "
              << accepted << " of " << proposed << " proposals accepted in "
              << rounds << " rounds\n";
    Expect(equal.first == got.end(), "drafted tokens differ from plain");
    Expect(accepted > 0, "no proposal accepted");
    if (argc == 4) {
      // Milliseconds of a one-token decode, a proposal and a verification of
      // each width (committing one row), at the drafted session's frontier.
      using Clock = std::chrono::steady_clock;
      const auto ms = [](Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t)
            .count();
      };
      constexpr int kRepeat = 20;
      auto t = Clock::now();
      for (int i = 0; i < kRepeat; ++i) {
        const auto next = Argmax(front);
        Require(spec->Forward(std::span(&next, 1), front, &error), error);
      }
      std::cerr << "timing decode " << ms(t) / kRepeat << " ms\n";
      std::uint32_t rows[l::Session::kMaxVerifyRows] = {Argmax(front)};
      t = Clock::now();
      for (int i = 0; i < kRepeat; ++i)
        (void)spec->Propose(rows[0], m->MaxDraft(), rows + 1);
      std::cerr << "timing propose " << ms(t) / kRepeat << " ms\n";
      for (std::size_t n = 1; n <= l::Session::kMaxVerifyRows; ++n) {
        t = Clock::now();
        for (int i = 0; i < kRepeat; ++i) {
          rows[0] = Argmax(front);
          Require(spec->Verify(std::span(rows, n), &error), error);
          Require(spec->CommitVerify(1, &error), error);
          Require(spec->ReadLogits(front, &error), error);
        }
        std::cerr << "timing verify " << n << " " << ms(t) / kRepeat << " ms\n";
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "lfm3_draft_test: " << e.what() << '\n';
    return 1;
  }
  std::cerr << (failures ? "FAILED\n" : "ALL PASS\n");
  return failures ? 1 : 0;
}
