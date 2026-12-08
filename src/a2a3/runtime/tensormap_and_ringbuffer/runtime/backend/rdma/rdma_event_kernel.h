/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#pragma once

#include "backend/rdma/rdma_completion_kernel.h"

namespace simpler::rdma {

inline constexpr uint32_t kEventAdapterAbi = 1;

template <typename Scratch>
inline __aicore__ auto native_scratch(Scratch &storage) {
    constexpr uint32_t bytes = pto::comm::rdma::kRdmaScratchBytes;
    static_assert(Scratch::Rows * Scratch::Cols * sizeof(typename Scratch::DType) >= 2 * bytes);
    // The ISA rejects a null scratch pointer. UB offset zero is a legal planner
    // result, so use the upper half of a planned allocation, never absolute UB0.
    pto::Tile<pto::TileType::Vec, uint8_t, 1, bytes> scratch;
    pto::TASSIGN(scratch, reinterpret_cast<uint64_t>(storage.data()) + bytes);
    return scratch;
}

// This state lives on the issuing AIV's stack, shared by all sessions in that
// invocation. Pending events reserve slab capacity without registering defer.
struct TaskEvents {
    AsyncCtx context;
    uint32_t pending = 0;
};

struct Session {
    pto::comm::AsyncSession native;
    TaskEvents *task = nullptr;
    __gm__ CommContext *domain = nullptr;
};

struct Event {
    pto::comm::AsyncEvent native;
    Session *session = nullptr;
    bool pending = false;
};

inline __aicore__ TaskEvents task_events(__gm__ int64_t *raw_args) { return {get_async_ctx(raw_args), 0}; }

template <typename Scratch>
inline __aicore__ Session make_session(TaskEvents &task, __gm__ int64_t *raw_context, Scratch &scratch) {
    auto temporary = native_scratch(scratch);
    Session result{};
    result.task = &task;
    result.domain = reinterpret_cast<__gm__ CommContext *>(raw_context);
    if (result.domain == nullptr || !async_ctx_is_deferred(task.context)) {
        fail_request(task.context);
        return result;
    }
    const auto &workspace = comm_workspace<CommWorkspaceKind::RDMA>(*result.domain);
    if (workspace.addr == 0 || workspace.size < sizeof(pto::comm::rdma::RdmaInfo) ||
        !pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
            temporary, reinterpret_cast<__gm__ uint8_t *>(workspace.addr), result.domain->rankId, result.native, 0, 0
        ))
        fail_request(task.context);
    return result;
}

template <bool Put, typename T, typename Scratch>
inline __aicore__ Event submit(
    Session &session, Scratch &scratch, __gm__ int64_t *local_context, __gm__ int64_t *remote_context, __gm__ T *dst,
    __gm__ T *src, int64_t bytes, int64_t peer
) {
    Event event{};
    auto &state = *session.task;
    auto &ctx = state.context;
    if (!session.native.valid || ctx.completion_error_code == nullptr ||
        *ctx.completion_error_code != SIMPLER_ERROR_NONE || ctx.completion_count == nullptr ||
        *ctx.completion_count > ctx.completion_capacity ||
        state.pending >= ctx.completion_capacity - *ctx.completion_count || bytes <= 0 || bytes > INT32_MAX ||
        peer < 0) {
        fail_request(ctx);
        return event;
    }
    auto *comm = session.domain;
    if (comm == nullptr || reinterpret_cast<__gm__ CommContext *>(local_context) != comm ||
        reinterpret_cast<__gm__ CommContext *>(remote_context) != comm || comm->rankNum == 0 ||
        comm->rankNum > COMM_MAX_RANK_NUM || comm->rankId >= comm->rankNum ||
        static_cast<uint64_t>(peer) >= comm->rankNum) {
        fail_request(ctx);
        return event;
    }
    const uint64_t local = comm->windowsIn[comm->rankId];
    // Both DSL pointers are views of the local registered allocation. Only the
    // offset of the remote endpoint is used; the provider supplies the peer VA.
    const uint64_t local_ptr = reinterpret_cast<uint64_t>(Put ? src : dst);
    const uint64_t remote_view = reinterpret_cast<uint64_t>(Put ? dst : src);
    if (local_ptr < local || remote_view < local) {
        fail_request(ctx);
        return event;
    }
    const RdmaTransferArgsV1 request{
        reinterpret_cast<uint64_t>(comm),
        static_cast<uint64_t>(peer),
        local_ptr - local,
        remote_view - local,
        static_cast<uint64_t>(bytes),
        0
    };
    ++state.pending;
    auto temporary = native_scratch(scratch);
    if (!submit_checked<Put, false>(ctx, request, temporary, session.native.syncId, &session.native, &event.native)) {
        fail_request(ctx);
        return event;
    }
    event.session = &session;
    event.pending = true;
    return event;
}

inline __aicore__ bool wait(Event &event, Session &session) {
    auto &state = *session.task;
    if (!event.pending || event.session != &session || !event.native.Wait(session.native))
        return fail_request(state.context);
    event.pending = false;
    --state.pending;
    return true;
}

inline __aicore__ void defer(Event &event, Session &session) {
    auto &state = *session.task;
    if (!event.pending || event.session != &session) {
        fail_request(state.context);
        return;
    }
    const auto &workspace = comm_workspace<CommWorkspaceKind::RDMA>(*session.domain);
    const CompletionToken token{
        event.native.handle, 0, COMPLETION_ENGINE_ROCE, COMPLETION_TYPE_RDMA_IN_DIE_EVENT_HANDLE, workspace.addr
    };
    if (!register_completion_condition(state.context, token)) {
        fail_request(state.context);
        return;
    }
    event.pending = false;
    --state.pending;
    pto2::detail::defer_flush(state.context);
}
}  // namespace simpler::rdma
