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

inline constexpr uint32_t kEventAdapterAbi = 2;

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

// A defer-only session owns no completion progress. The submission helper
// records every accepted request in the issuing task; AICPU observes it after FIN.
struct Session {
    pto::comm::AsyncSession native;
    AsyncCtx context;
    __gm__ CommContext *domain = nullptr;
};

template <typename Scratch>
inline __aicore__ Session make_session(__gm__ int64_t *raw_args, __gm__ int64_t *raw_context, Scratch &scratch) {
    auto temporary = native_scratch(scratch);
    Session result{};
    result.context = get_async_ctx(raw_args);
    result.domain = reinterpret_cast<__gm__ CommContext *>(raw_context);
    if (result.domain == nullptr || !async_ctx_is_deferred(result.context)) {
        fail_request(result.context);
        return result;
    }
    const auto &workspace = comm_workspace<CommWorkspaceKind::RDMA>(*result.domain);
    if (workspace.addr == 0 || workspace.size < sizeof(pto::comm::rdma::RdmaInfo) ||
        !pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
            temporary, reinterpret_cast<__gm__ uint8_t *>(workspace.addr), result.domain->rankId, result.native, 0, 0
        ))
        fail_request(result.context);
    return result;
}

template <bool Put, typename T, typename Scratch>
inline __aicore__ void submit(
    Session &session, Scratch &scratch, __gm__ int64_t *local_context, __gm__ int64_t *remote_context, __gm__ T *dst,
    __gm__ T *src, int64_t bytes, int64_t peer
) {
    auto &ctx = session.context;
    if (!session.native.valid || ctx.completion_error_code == nullptr ||
        *ctx.completion_error_code != SIMPLER_ERROR_NONE || ctx.completion_count == nullptr ||
        *ctx.completion_count > ctx.completion_capacity || *ctx.completion_count == ctx.completion_capacity ||
        bytes <= 0 || bytes > INT32_MAX || peer < 0) {
        fail_request(ctx);
        return;
    }
    auto *comm = session.domain;
    if (comm == nullptr || reinterpret_cast<__gm__ CommContext *>(local_context) != comm ||
        reinterpret_cast<__gm__ CommContext *>(remote_context) != comm || comm->rankNum == 0 ||
        comm->rankNum > COMM_MAX_RANK_NUM || comm->rankId >= comm->rankNum ||
        static_cast<uint64_t>(peer) >= comm->rankNum) {
        fail_request(ctx);
        return;
    }
    const uint64_t local = comm->windowsIn[comm->rankId];
    // Both DSL pointers are views of the local registered allocation. Only the
    // offset of the remote endpoint is used; the provider supplies the peer VA.
    const uint64_t local_ptr = reinterpret_cast<uint64_t>(Put ? src : dst);
    const uint64_t remote_view = reinterpret_cast<uint64_t>(Put ? dst : src);
    if (local_ptr < local || remote_view < local) {
        fail_request(ctx);
        return;
    }
    const RdmaTransferArgsV1 request{
        reinterpret_cast<uint64_t>(comm),
        static_cast<uint64_t>(peer),
        local_ptr - local,
        remote_view - local,
        static_cast<uint64_t>(bytes),
        0
    };
    auto temporary = native_scratch(scratch);
    // Match URMA: the verified explicit defer is a codegen marker. Register
    // exactly once here, using this reusable session, and propagate all failures.
    if (!submit_checked<Put>(ctx, request, temporary, session.native.syncId, &session.native)) fail_request(ctx);
}

}  // namespace simpler::rdma
