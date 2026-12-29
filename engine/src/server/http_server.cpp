#include "spark/server.hpp"
#include "http_codec.hpp"
#include "http_server_internal.hpp"
#include "spark/cluster_control.hpp"
#include "spark/constrained_decoder.hpp"
#include "spark/json_lite.hpp"
#include "spark/log.hpp"
#include "spark/runtime_config.hpp"
#include "spark/vision.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace spark {

namespace srv_internal {

namespace {
volatile sig_atomic_t g_signal_stop = 0;
}

bool is_signal_stop() noexcept {
    return g_signal_stop != 0;
}

void reset_signal_stop() noexcept {
    g_signal_stop = 0;
}

void handle_shutdown_signal(int) noexcept {
    g_signal_stop = 1;
}

}  // namespace srv_internal

using namespace srv_internal;

namespace {

static constexpr size_t kMaxPendingSseChunks = 4096;
static constexpr int kProbeConnHeadroom = 16;

void format_sse_tokens(const std::deque<int32_t>& toks,
                       const Tokenizer& tokenizer,
                       int32_t eos_id,
                       const std::string& req_id,
                       int64_t created_ts,
                       const std::string& model_name,
                       bool is_completion,
                       SseStreamState& sstate,
                       std::deque<std::string>& out_chunks) {
    for (int32_t tok : toks) {
        if (tok == eos_id) continue;
        std::string piece = decode_token_for_sse(tokenizer, tok, sstate.utf8_carry, is_completion);
        if (piece.empty()) continue;
        if (is_completion) {
            out_chunks.push_back("data: " + http::build_sse_chunk_json(
                req_id, created_ts, model_name, true, nullptr, &piece, nullptr) + "\n\n");
        } else {
            auto deltas = sstate.parser.feed(piece);
            queue_sse_parser_deltas(req_id, created_ts, model_name, false, deltas, out_chunks);
        }
    }
}

void drain_live_sse_chunks(int client_fd,
                           const std::string& req_id,
                           int64_t created_ts,
                           const std::string& model_name,
                           bool is_completion,
                           const Tokenizer& tokenizer,
                           int32_t eos_id,
                           const std::shared_ptr<std::atomic<bool>>& client_disconnected,
                           SseStreamState& sstate) {
    for (;;) {
        std::deque<int32_t> local_toks;
        bool done = false;
        {
            std::unique_lock<std::mutex> lk(sstate.mu);
            sstate.cv.wait_for(lk, std::chrono::seconds(10),
                               [&]() { return !sstate.pending_toks.empty() || sstate.gen_done; });
            local_toks.swap(sstate.pending_toks);
            done = sstate.gen_done;
        }
        std::deque<std::string> local_q;
        if (!local_toks.empty()) {
            format_sse_tokens(local_toks, tokenizer, eos_id, req_id, created_ts, model_name,
                              is_completion, sstate, local_q);
        } else if (!done) {
            local_q.emplace_back(": ping\n\n");
        }
        bool send_ok = true;
        for (const auto& c : local_q) {
            if (!http::send_all_str(client_fd, c)) {
                send_ok = false;
                break;
            }
        }
        if (!send_ok) {
            if (client_disconnected) client_disconnected->store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(sstate.mu);
            sstate.write_ok = false;
            sstate.pending_toks.clear();
        }
        if (done) break;
    }
}

void send_final_sse_chunks(int client_fd,
                           const std::string& req_id,
                           int64_t created_ts,
                           const std::string& model_name,
                           bool is_completion,
                           bool has_tools,
                           bool include_usage,
                           int max_new_tokens,
                           const std::vector<int32_t>& out_ids,
                           const GenerationStats& stats,
                           const Tokenizer& tokenizer,
                           int32_t eos_id,
                           SseStreamState& sstate) {
    std::deque<std::string> final_chunks;
    {
        std::lock_guard<std::mutex> lk(sstate.mu);
        const bool write_ok = sstate.write_ok;
        if (write_ok && !sstate.pending_toks.empty()) {
            format_sse_tokens(sstate.pending_toks, tokenizer, eos_id, req_id, created_ts, model_name,
                              is_completion, sstate, final_chunks);
            sstate.pending_toks.clear();
        }
        if (write_ok && !sstate.streamed_any) {
            for (int32_t tok : out_ids) {
                if (tok == eos_id) break;
                std::string piece = decode_token_for_sse(tokenizer, tok, sstate.utf8_carry, is_completion);
                if (piece.empty()) continue;
                if (is_completion) {
                    final_chunks.push_back("data: " + http::build_sse_chunk_json(
                        req_id, created_ts, model_name, true, nullptr, &piece, nullptr) + "\n\n");
                } else {
                    auto deltas = sstate.parser.feed(piece);
                    queue_sse_parser_deltas(req_id, created_ts, model_name, false, deltas, final_chunks);
                }
            }
        }
        if (write_ok) {
            if (!sstate.utf8_carry.empty()) {
                sstate.utf8_carry.clear();
                std::string repl = "\xEF\xBF\xBD";
                if (is_completion) {
                    final_chunks.push_back("data: " + http::build_sse_chunk_json(
                        req_id, created_ts, model_name, true, nullptr, &repl, nullptr) + "\n\n");
                } else {
                    auto deltas = sstate.parser.feed(repl);
                    queue_sse_parser_deltas(req_id, created_ts, model_name, false, deltas, final_chunks);
                }
            }
            if (!is_completion) {
                auto fin_deltas = sstate.parser.finish();
                queue_sse_parser_deltas(req_id, created_ts, model_name, false, fin_deltas, final_chunks);
            }
            const bool hit_eos = (!out_ids.empty() && out_ids.back() == eos_id);
            const std::string finish_reason = (!is_completion && has_tools && sstate.parser.saw_tool_calls())
                ? "tool_calls"
                : (hit_eos ? "stop" : (static_cast<int>(out_ids.size()) >= max_new_tokens ? "length" : "stop"));
            final_chunks.push_back("data: " + http::build_sse_chunk_json(
                req_id, created_ts, model_name, is_completion, nullptr, nullptr, &finish_reason) + "\n\n");
            if (include_usage) {
                final_chunks.push_back("data: " + http::build_sse_usage_chunk_json(
                    req_id, created_ts, model_name, is_completion,
                    stats.prompt_tokens, stats.generated_tokens, stats.cached_prompt_tokens) + "\n\n");
            }
            final_chunks.push_back("data: [DONE]\n\n");
        }
    }
    for (const auto& c : final_chunks) {
        if (!http::send_all_str(client_fd, c)) break;
    }
}

}  // namespace

OpenAIServer::OpenAIServer(DeepSeekV41Model& model,
                           Tokenizer& tokenizer,
                           std::shared_ptr<Communicator> comm,
                           std::string served_model_name)
    : model_(model), tokenizer_(tokenizer), comm_(std::move(comm)), served_model_name_(std::move(served_model_name)) {
    const auto& rcfg = RuntimeConfig::global();
    default_expert_topp_ = model_.default_expert_topp();
    max_batch_ = rcfg.max_batch;
    max_concurrent_conns_ = rcfg.max_conns;
    max_pending_reqs_ = rcfg.max_queue;
    api_key_ = rcfg.api_key;
}

void OpenAIServer::request_stop() {
    stop_requested_.store(true);
    queue_cv_.notify_all();
}

void OpenAIServer::run_worker_loop(DeepSeekV41Model& model, Communicator& comm) {
    run_cluster_worker_loop(model, comm);
}

std::shared_ptr<VocabByteIndex> OpenAIServer::get_or_build_vocab_index() {
    std::lock_guard<std::mutex> lk(vocab_idx_mu_);
    if (!vocab_index_) {
        vocab_index_ = VocabByteIndex::build(tokenizer_, model_.config().vocab_size);
    }
    return vocab_index_;
}

bool OpenAIServer::is_req_abandoned(const std::shared_ptr<PendingChatReq>& r) noexcept {
    if (!r) return true;
    if (r->client_disconnected && r->client_disconnected->load(std::memory_order_relaxed)) {
        return true;
    }
    if (poll_socket_disconnected(r->client_fd)) {
        if (r->client_disconnected) r->client_disconnected->store(true, std::memory_order_relaxed);
        return true;
    }
    return false;
}

bool OpenAIServer::enqueue_inference_request(int client_fd, const std::shared_ptr<PendingChatReq>& pr) {
    {
        // Fast check without holding queue_mu_ across blocking socket writes!
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (stop_requested_.load() || is_signal_stop()) {
            send_error_resp(client_fd, "503 Service Unavailable", "Server is shutting down", "server_error");
            return false;
        }
        if (pending_.size() >= max_pending_reqs_) {
            send_error_resp(client_fd, "503 Service Unavailable", "Server request queue is full", "server_error");
            return false;
        }
    }
    if (pr->stream) {
        // Send SSE HTTP headers on the client thread OUTSIDE queue_mu_!
        std::string sse_hdr = http::build_sse_http_headers();
        if (!http::send_all_str(client_fd, sse_hdr)) {
            pr->client_disconnected->store(true, std::memory_order_relaxed);
            return false;
        }
        if (!pr->is_completion) {
            std::string role = "assistant";
            std::string init_chunk = "data: " + http::build_sse_chunk_json(
                pr->request_id, pr->created_ts, served_model_name_, false,
                &role, nullptr, nullptr) + "\n\n";
            if (!http::send_all_str(client_fd, init_chunk)) {
                pr->client_disconnected->store(true, std::memory_order_relaxed);
                return false;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (stop_requested_.load() || is_signal_stop()) {
            if (!pr->stream) {
                send_error_resp(client_fd, "503 Service Unavailable", "Server is shutting down", "server_error");
            } else {
                metrics_http_errors_.fetch_add(1, std::memory_order_relaxed);
                http::send_all_str(client_fd,
                                   "data: {\"error\":{\"message\":\"Server is shutting down\"}}\n\ndata: [DONE]\n\n");
            }
            return false;
        }
        if (pending_.size() >= max_pending_reqs_) {
            if (!pr->stream) {
                send_error_resp(client_fd, "503 Service Unavailable", "Server request queue is full", "server_error");
            } else {
                metrics_http_errors_.fetch_add(1, std::memory_order_relaxed);
                http::send_all_str(client_fd,
                                   "data: {\"error\":{\"message\":\"Server request queue is full\"}}\n\ndata: [DONE]\n\n");
            }
            return false;
        }
        pending_.push_back(pr);
    }
    queue_cv_.notify_one();
    return true;
}

void OpenAIServer::dispatch_inference_and_respond(int client_fd, const std::shared_ptr<PendingChatReq>& pr) {
    std::shared_ptr<SseStreamState> sstate;
    const int32_t eos_id = model_.config().eos_token_id;

    if (pr->stream) {
        const bool stream_think = (!pr->is_completion && pr->thinking && tokenizer_.token_id("</think>") >= 0);
        sstate = std::make_shared<SseStreamState>(stream_think, pr->has_tools);
        auto disc = pr->client_disconnected;
        pr->on_token = [sstate, disc](int32_t tok) {
            std::lock_guard<std::mutex> lk(sstate->mu);
            sstate->streamed_any = true;
            if (!sstate->write_ok) return;
            sstate->pending_toks.push_back(tok);
            if (sstate->pending_toks.size() > kMaxPendingSseChunks) {
                sstate->write_ok = false;
                sstate->pending_toks.clear();
                if (disc) disc->store(true, std::memory_order_relaxed);
            }
            sstate->cv.notify_one();
        };
        pr->on_done = [sstate]() {
            std::lock_guard<std::mutex> lk(sstate->mu);
            sstate->gen_done = true;
            sstate->cv.notify_one();
        };
    }

    auto fut = pr->promise.get_future();
    if (!enqueue_inference_request(client_fd, pr)) {
        return;
    }

    if (pr->stream && sstate) {
        drain_live_sse_chunks(client_fd, pr->request_id, pr->created_ts, served_model_name_,
                              pr->is_completion, tokenizer_, eos_id, pr->client_disconnected, *sstate);
    }

    PendingResult res;
    try {
        res = fut.get();
    } catch (const std::exception& e) {
        metrics_requests_errors_.fetch_add(1, std::memory_order_relaxed);
        if (!pr->stream) {
            send_error_resp(client_fd, "500 Internal Server Error", e.what(), "server_error");
        } else {
            metrics_http_errors_.fetch_add(1, std::memory_order_relaxed);
            std::string err_ev = "data: {\"error\":{\"message\":\"" + json_escape(e.what()) + "\"}}\n\ndata: [DONE]\n\n";
            http::send_all_str(client_fd, err_ev);
        }
        return;
    }

    if (pr->client_disconnected->load(std::memory_order_relaxed) && res.stats.prompt_tokens == 0) {
        return;
    }

    metrics_requests_total_.fetch_add(1, std::memory_order_relaxed);
    metrics_prompt_tokens_.fetch_add(static_cast<uint64_t>(res.stats.prompt_tokens), std::memory_order_relaxed);
    metrics_generated_tokens_.fetch_add(static_cast<uint64_t>(res.stats.generated_tokens), std::memory_order_relaxed);
    metrics_dspark_drafted_.fetch_add(static_cast<uint64_t>(res.stats.dspark_drafted), std::memory_order_relaxed);
    metrics_dspark_accepted_.fetch_add(static_cast<uint64_t>(res.stats.dspark_accepted), std::memory_order_relaxed);
    metrics_copy_drafted_.fetch_add(static_cast<uint64_t>(res.stats.copy_drafted), std::memory_order_relaxed);
    metrics_copy_accepted_.fetch_add(static_cast<uint64_t>(res.stats.copy_accepted), std::memory_order_relaxed);

    if (!pr->stream) {
        std::string resp_body = build_chat_json(
            pr->request_id, pr->created_ts, res.out_ids, res.stats,
            pr->params.max_new_tokens, pr->is_completion, pr->thinking, pr->has_tools);
        http::send_http_response(client_fd, "200 OK", "application/json", resp_body);
    } else {
        send_final_sse_chunks(client_fd, pr->request_id, pr->created_ts, served_model_name_,
                              pr->is_completion, pr->has_tools, pr->include_usage,
                              pr->params.max_new_tokens, res.out_ids, res.stats,
                              tokenizer_, eos_id, *sstate);
    }
}

void OpenAIServer::run_accept_loop(int sfd) {
    while (!stop_requested_.load() && !is_signal_stop()) {
        struct pollfd pfd{};
        pfd.fd = sfd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;
        {
            int nodelay = 1;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        }
        if (active_conns_.fetch_add(1) >= max_concurrent_conns_ + kProbeConnHeadroom) {
            active_conns_.fetch_sub(1);
            metrics_http_errors_.fetch_add(1, std::memory_order_relaxed);
            struct timeval stv{};
            stv.tv_sec = 1;
            setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            http::send_openai_error(cfd, "503 Service Unavailable", "Too many concurrent connections", "server_error");
            ::close(cfd);
            continue;
        }
        {
            std::lock_guard<std::mutex> clk(conns_mu_);
            active_client_fds_.insert(cfd);
        }
        try {
            std::thread([this, cfd]() {
                struct ConnGuard {
                    OpenAIServer* self;
                    int fd;
                    ~ConnGuard() {
                        std::lock_guard<std::mutex> clk(self->conns_mu_);
                        self->active_client_fds_.erase(fd);
                        ::close(fd);
                        if (self->active_conns_.fetch_sub(1) == 1) {
                            self->conns_cv_.notify_all();
                        }
                    }
                } guard{this, cfd};
                try {
                    handle_client(cfd);
                } catch (const std::exception& e) {
                    SPARK_LOG_WARN("HTTP request error: " << e.what());
                }
            }).detach();
        } catch (const std::exception& e) {
            metrics_http_errors_.fetch_add(1, std::memory_order_relaxed);
            struct timeval stv{};
            stv.tv_sec = 1;
            setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            http::send_openai_error(cfd, "503 Service Unavailable", "Failed to spawn worker thread", "server_error");
            {
                std::lock_guard<std::mutex> clk(conns_mu_);
                active_client_fds_.erase(cfd);
                ::close(cfd);
                if (active_conns_.fetch_sub(1) == 1) {
                    conns_cv_.notify_all();
                }
            }
            SPARK_LOG_ERROR("Client thread spawn failed: " << e.what());
        }
    }
}

void OpenAIServer::collect_next_batch(std::vector<std::shared_ptr<PendingChatReq>>& batch) {
    std::vector<std::shared_ptr<PendingChatReq>> abandoned;
    {
        std::unique_lock<std::mutex> lk(queue_mu_);
        queue_cv_.wait_for(lk, std::chrono::milliseconds(200), [this]() {
            return !pending_.empty() || stop_requested_.load() || is_signal_stop();
        });
        if (stop_requested_.load() || is_signal_stop()) return;
        auto is_solo_req = [](const std::shared_ptr<PendingChatReq>& r) {
            return r->constrained != nullptr || !r->images.empty();
        };
        while (!pending_.empty() && static_cast<int>(batch.size()) < max_batch_ * 2) {
            if (is_req_abandoned(pending_.front())) {
                abandoned.push_back(std::move(pending_.front()));
                pending_.pop_front();
                continue;
            }
            if (!batch.empty()) {
                if (is_solo_req(pending_.front())) break;
                if (std::fabs(pending_.front()->params.expert_topp - batch.front()->params.expert_topp) > 1e-6f) {
                    break;
                }
            }
            batch.push_back(std::move(pending_.front()));
            pending_.pop_front();
            if (is_solo_req(batch.back())) break;
        }
    }
    for (auto& ar : abandoned) {
        try { ar->promise.set_value(PendingResult{}); } catch (...) {}
        if (ar->on_done) ar->on_done();
    }
}

void OpenAIServer::execute_single_request(const std::shared_ptr<PendingChatReq>& r) {
    if (r->constrained) r->params.force_rank0_sampling = true;
    std::vector<uint8_t> img_bytes;
    if (!r->images.empty()) serialize_images(r->images, img_bytes);
    if (comm_ && comm_->world_size() > 1) {
        CtrlHeader hdr = pack_req_hdr(r->prompt_ids, r->params, static_cast<uint32_t>(img_bytes.size()));
        comm_->broadcast_ctrl_bytes_host(&hdr, sizeof(hdr), 0);
        comm_->broadcast_ctrl_bytes_host(r->prompt_ids.data(), r->prompt_ids.size() * sizeof(int32_t), 0);
        if (!img_bytes.empty()) {
            comm_->broadcast_ctrl_bytes_host(img_bytes.data(), img_bytes.size(), 0);
        }
    }
    std::exception_ptr cb_err = nullptr;
    std::function<void(float*, int)> logit_proc;
    std::function<void(int32_t)> wrapped_on_token;
    if (r->constrained) {
        auto dec = r->constrained;
        auto disc = r->client_disconnected;
        logit_proc = [dec, disc, &cb_err](float* logits, int V) noexcept {
            if (cb_err) return;
            try {
                dec->mask_logits(logits, V);
            } catch (...) {
                cb_err = std::current_exception();
                if (disc) disc->store(true, std::memory_order_relaxed);
            }
        };
    }
    if (r->constrained || r->on_token) {
        auto dec = r->constrained;
        auto orig_cb = r->on_token;
        auto disc = r->client_disconnected;
        wrapped_on_token = [dec, orig_cb, disc, &cb_err](int32_t tok) noexcept {
            if (cb_err) return;
            try {
                if (dec) dec->accept_token(tok);
                if (orig_cb) orig_cb(tok);
            } catch (...) {
                cb_err = std::current_exception();
                if (disc) disc->store(true, std::memory_order_relaxed);
            }
        };
    }
    uint32_t stop_poll_cnt = 0;
    auto should_stop = [disc = r->client_disconnected, cfd = r->client_fd, &cb_err, &stop_poll_cnt, this]() noexcept -> bool {
        if (cb_err != nullptr || stop_requested_.load(std::memory_order_relaxed) || is_signal_stop()) {
            return true;
        }
        if (disc && disc->load(std::memory_order_relaxed)) return true;
        if ((stop_poll_cnt++ & 7u) == 0u && poll_socket_disconnected(cfd)) {
            if (disc) disc->store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    };
    GenerationStats st{};
    auto out_ids = model_.generate(r->prompt_ids, r->params, &st, wrapped_on_token, logit_proc,
                                   r->images.empty() ? nullptr : &r->images,
                                   should_stop);
    if (cb_err) {
        try { r->promise.set_exception(cb_err); } catch (...) {}
    } else {
        r->promise.set_value(PendingResult{std::move(out_ids), st});
    }
    if (r->on_done) r->on_done();
}

void OpenAIServer::execute_batch_requests(std::vector<std::shared_ptr<PendingChatReq>>& batch) {
    const bool enable_cont_admit = (max_batch_ > 1);
    const float base_topp = batch.front()->params.expert_topp;
    std::vector<BatchRequest> breqs;
    breqs.reserve(batch.size());
    for (auto& r : batch) breqs.push_back(BatchRequest{r->prompt_ids, r->params});
    if (comm_ && comm_->world_size() > 1) {
        broadcast_batch_requests(*comm_, kSparkBatchMagic, breqs, max_batch_, enable_cont_admit ? 1u : 0u);
    }
    std::vector<std::exception_ptr> slot_errs(batch.size(), nullptr);
    std::vector<uint8_t> slot_completed(batch.size(), 0);
    auto on_slot_token = [&batch, &slot_errs](int idx, int32_t tok) noexcept {
        if (idx < 0 || static_cast<size_t>(idx) >= batch.size()) return;
        const size_t u = static_cast<size_t>(idx);
        if (slot_errs[u]) return;
        try {
            if (batch[u]->on_token) batch[u]->on_token(tok);
        } catch (...) {
            slot_errs[u] = std::current_exception();
            if (batch[u]->client_disconnected) {
                batch[u]->client_disconnected->store(true, std::memory_order_relaxed);
            }
        }
    };
    auto should_stop_slot = [&batch, &slot_errs, this](int idx) noexcept -> bool {
        if (stop_requested_.load(std::memory_order_relaxed) || is_signal_stop()) return true;
        if (idx < 0 || static_cast<size_t>(idx) >= batch.size()) return true;
        const size_t u = static_cast<size_t>(idx);
        if (slot_errs[u] != nullptr) return true;
        return is_req_abandoned(batch[u]);
    };
    auto on_slot_done = [&batch, &slot_errs, &slot_completed](int idx, const BatchResult& res) {
        if (idx < 0 || static_cast<size_t>(idx) >= batch.size()) return;
        const size_t u = static_cast<size_t>(idx);
        if (slot_completed[u]) return;
        slot_completed[u] = 1;
        if (slot_errs[u]) {
            try { batch[u]->promise.set_exception(slot_errs[u]); } catch (...) {}
        } else {
            try { batch[u]->promise.set_value(PendingResult{res.output_tokens, res.stats}); } catch (...) {}
        }
        if (batch[u]->on_done) batch[u]->on_done();
    };
    std::function<int(int, std::vector<BatchRequest>&)> poll_admit;
    if (enable_cont_admit) {
        poll_admit = [this, &batch, &slot_errs, &slot_completed, base_topp](int max_new, std::vector<BatchRequest>& out) -> int {
            std::vector<std::shared_ptr<PendingChatReq>> admitted;
            std::vector<std::shared_ptr<PendingChatReq>> abandoned;
            if (!stop_requested_.load(std::memory_order_relaxed) && !is_signal_stop() && max_new > 0) {
                std::lock_guard<std::mutex> lk(queue_mu_);
                while (!pending_.empty() && static_cast<int>(admitted.size()) < max_new) {
                    auto& f = pending_.front();
                    if (is_req_abandoned(f)) {
                        abandoned.push_back(std::move(f));
                        pending_.pop_front();
                        continue;
                    }
                    if (f->constrained != nullptr || !f->images.empty() ||
                        std::fabs(f->params.expert_topp - base_topp) > 1e-6f) {
                        break;
                    }
                    admitted.push_back(std::move(f));
                    pending_.pop_front();
                }
            }
            for (auto& ar : abandoned) {
                try { ar->promise.set_value(PendingResult{}); } catch (...) {}
                if (ar->on_done) ar->on_done();
            }
            std::vector<BatchRequest> new_breqs;
            new_breqs.reserve(admitted.size());
            for (auto& r : admitted) new_breqs.push_back(BatchRequest{r->prompt_ids, r->params});
            if (comm_ && comm_->world_size() > 1) {
                broadcast_batch_requests(*comm_, kSparkAdmitMagic, new_breqs);
            }
            for (size_t i = 0; i < admitted.size(); ++i) {
                out.push_back(std::move(new_breqs[i]));
                batch.push_back(std::move(admitted[i]));
                slot_errs.push_back(nullptr);
                slot_completed.push_back(0);
            }
            return static_cast<int>(admitted.size());
        };
    }
    auto results = model_.generate_batch(breqs, max_batch_, nullptr, on_slot_token, should_stop_slot, on_slot_done, poll_admit);
    for (size_t i = 0; i < batch.size(); ++i) {
        if (!slot_completed[i]) on_slot_done(static_cast<int>(i), results[i]);
    }
}

void OpenAIServer::drain_pending_and_clients(bool fatal_cluster_error) {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        while (!pending_.empty()) {
            auto pr_drop = std::move(pending_.front());
            pending_.pop_front();
            try {
                pr_drop->promise.set_exception(
                    std::make_exception_ptr(std::runtime_error("Server shutting down")));
            } catch (...) {}
            if (pr_drop->on_done) pr_drop->on_done();
        }
    }

    if (!fatal_cluster_error && comm_ && comm_->world_size() > 1) {
        try {
            CtrlHeader sh{};
            sh.magic = kSparkShutdownMagic;
            comm_->broadcast_ctrl_bytes_host(&sh, sizeof(sh), 0);
        } catch (...) {}
    }

    // Force-unblock all active client sockets (eliminates detached-thread UAF on shutdown!)
    {
        std::unique_lock<std::mutex> clk(conns_mu_);
        for (int fd : active_client_fds_) {
            ::shutdown(fd, SHUT_RDWR);
        }
        conns_cv_.wait(clk, [this]() { return active_conns_.load() == 0; });
    }
}

void OpenAIServer::serve(const std::string& host, int port) {
    if (port < 0 || port > 65535) {
        throw std::invalid_argument("Invalid HTTP port: " + std::to_string(port));
    }

    std::signal(SIGPIPE, SIG_IGN);
    reset_signal_stop();
    stop_requested_.store(false);
    auto prev_sigint = std::signal(SIGINT, handle_shutdown_signal);
    auto prev_sigterm = std::signal(SIGTERM, handle_shutdown_signal);

    int actual_port = port;
    int sfd = bind_and_listen_http_socket(host, port, prev_sigint, prev_sigterm, actual_port);
    listen_fd_ = sfd;
    bound_port_.store(actual_port);

    SPARK_LOG_INFO("OpenAI API listening on http://" << host << ":" << actual_port
                   << "/v1 (model=" << served_model_name_
                   << ", max_seq_len=" << model_.config().runtime_max_seq_len
                   << ", max_batch=" << max_batch_
                   << ", auth=" << (api_key_.empty() ? "off" : "bearer") << ")");

    std::thread accept_th;
    struct ServerShutdownGuard {
        OpenAIServer* self;
        std::thread& accept_thread;
        void (*prev_int)(int);
        void (*prev_term)(int);
        ~ServerShutdownGuard() {
            self->stop_requested_.store(true);
            if (self->listen_fd_ >= 0) ::shutdown(self->listen_fd_, SHUT_RDWR);
            if (accept_thread.joinable()) accept_thread.join();
            if (self->listen_fd_ >= 0) {
                ::close(self->listen_fd_);
                self->listen_fd_ = -1;
            }
            self->bound_port_.store(0);
            {
                std::unique_lock<std::mutex> clk(self->conns_mu_);
                for (int fd : self->active_client_fds_) ::shutdown(fd, SHUT_RDWR);
                self->conns_cv_.wait(clk, [s = self]() { return s->active_conns_.load() == 0; });
            }
            std::signal(SIGINT, prev_int);
            std::signal(SIGTERM, prev_term);
        }
    } shutdown_guard{this, accept_th, prev_sigint, prev_sigterm};

    accept_th = std::thread([this, sfd]() { run_accept_loop(sfd); });

    auto last_keepalive = std::chrono::steady_clock::now();
    bool fatal_cluster_error = false;

    while (!stop_requested_.load() && !is_signal_stop()) {
        std::vector<std::shared_ptr<PendingChatReq>> batch;
        collect_next_batch(batch);
        if (stop_requested_.load() || is_signal_stop()) break;
        if (batch.empty()) {
            if (comm_ && comm_->world_size() > 1) {
                auto now = std::chrono::steady_clock::now();
                if (now - last_keepalive >= std::chrono::seconds(4)) {
                    CtrlHeader ka{};
                    ka.magic = kSparkKeepaliveMagic;
                    try {
                        comm_->broadcast_ctrl_bytes_host(&ka, sizeof(ka), 0);
                        last_keepalive = now;
                    } catch (const std::exception& e) {
                        SPARK_LOG_ERROR("Worker keepalive failed (" << e.what() << "), shutting down");
                        fatal_cluster_error = true;
                        break;
                    }
                }
            }
            continue;
        }

        last_keepalive = std::chrono::steady_clock::now();
        try {
            const bool force_solo = (batch.size() == 1) &&
                (max_batch_ <= 1 || batch[0]->constrained != nullptr || !batch[0]->images.empty() ||
                 batch[0]->params.enable_tree_dspark || RuntimeConfig::global().tree_dspark);
            if (force_solo) execute_single_request(batch[0]);
            else execute_batch_requests(batch);
        } catch (const std::exception& e) {
            auto eptr = std::current_exception();
            for (auto& r : batch) {
                try { r->promise.set_exception(eptr); } catch (...) {}
                if (r->on_done) r->on_done();
            }
            if (comm_ && comm_->world_size() > 1) {
                SPARK_LOG_ERROR("Multi-rank inference error (" << e.what() << "), stopping cluster");
                fatal_cluster_error = true;
                break;
            }
        }
    }

    stop_requested_.store(true);
    if (listen_fd_ >= 0) ::shutdown(listen_fd_, SHUT_RDWR);
    if (accept_th.joinable()) accept_th.join();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    bound_port_.store(0);
    drain_pending_and_clients(fatal_cluster_error);
}

}  // namespace spark
