// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <fmt/core.h>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>
#include <torch/csrc/distributed/c10d/nccl2/NcclApi.hpp>
#include <string_view>

namespace c10d::nccl2 {

#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
#define NCCL2_HAS_COLL_CONFIG
#endif

namespace {

bool isEmptyVendorOptions(const c10::IValue& value) {
  return (value.isTuple() && value.toTupleRef().elements().empty()) ||
      (value.isList() && value.toListRef().empty());
}

// Configs without settings use the plain API on every rank.
bool hasSettings(const c10::Dict<std::string, c10::IValue>& config) {
  for (const auto& item : config) {
    const auto& value = item.value();
    if (!value.isNone() &&
        !(item.key() == "vendor_options" && isEmptyVendorOptions(value))) {
      return true;
    }
  }
  return false;
}

#ifdef NCCL2_HAS_COLL_CONFIG

struct NativeCollConfig {
  ncclCollConfig_t config = NCCL_COLLCONFIG_INITIALIZER;
  std::string algSelection;
};

int toConfigInt(const std::string& key, const c10::IValue& value) {
  TORCH_CHECK_TYPE(
      value.isInt() || value.isBool(),
      "Collective config '",
      key,
      "' must be an int, got ",
      value.tagKind());
  auto i =
      value.isBool() ? static_cast<int64_t>(value.toBool()) : value.toInt();
  TORCH_CHECK_VALUE(
      i >= std::numeric_limits<int>::min() &&
          i <= std::numeric_limits<int>::max(),
      "Collective config '",
      key,
      "' is out of range: ",
      i);
  return static_cast<int>(i);
}
#endif

} // namespace

MaterializedCollectiveConfig materializeCollConfig(
    const OptionalCollectiveConfig& config) {
  TORCH_CHECK(
      !config.has_value() || config->empty(),
      "Per-collective NCCL configuration is not supported in this build");
  return {};
}

// DefaultNcclApi implementation
std::string_view DefaultNcclApi::getErrorString(ncclResult_t result) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclGetErrorString(result);
}

std::string DefaultNcclApi::getLastError(ncclComm_t comm) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  const char* lastError = ncclGetLastError(comm);
  return lastError ? std::string(lastError) : std::string();
}

ncclResult_t DefaultNcclApi::getUniqueId(ncclUniqueId* uniqueId) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclGetUniqueId(uniqueId);
}

ncclResult_t DefaultNcclApi::commInitRankConfig(
    ncclComm_t* comm,
    int nranks,
    ncclUniqueId commId,
    int rank,
    ncclConfig_t* config) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommInitRankConfig(comm, nranks, commId, rank, config);
}

ncclResult_t DefaultNcclApi::commInitRankScalable(
    ncclComm_t* comm,
    int nranks,
    int rank,
    int nId,
    ncclUniqueId* commIds,
    ncclConfig_t* config) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommInitRankScalable(comm, nranks, rank, nId, commIds, config);
}

ncclResult_t DefaultNcclApi::commDestroy(ncclComm_t comm) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommDestroy(comm);
}

ncclResult_t DefaultNcclApi::commAbort(ncclComm_t comm) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommAbort(comm);
}

ncclResult_t DefaultNcclApi::commRevoke(ncclComm_t comm) {
  std::lock_guard<std::mutex> lock(api_mutex_);
#ifdef NCCL_HAS_COMM_REVOKE
  return ncclCommRevoke(comm, 0);
#else
  std::ignore = comm;
  TC_LOG(ERROR) << "NCCL version " << NCCL_VERSION_CODE
                << " does not support ncclCommRevoke API";
  return ncclInvalidUsage;
#endif
}

ncclResult_t DefaultNcclApi::commGetAsyncError(
    ncclComm_t comm,
    ncclResult_t* asyncError) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommGetAsyncError(comm, asyncError);
}

ncclResult_t DefaultNcclApi::commSplit(
    ncclComm_t comm,
    int color,
    int key,
    ncclComm_t* newcomm,
    ncclConfig_t* config) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommSplit(comm, color, key, newcomm, config);
}

ncclResult_t DefaultNcclApi::commShrink(
    ncclComm_t comm,
    int* excludeRanksList,
    int excludeRanksCount,
    ncclComm_t* newcomm,
    ncclConfig_t* config,
    int shrinkFlags) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommShrink(
      comm, excludeRanksList, excludeRanksCount, newcomm, config, shrinkFlags);
}

ncclResult_t DefaultNcclApi::commGetUniqueId(
    ncclComm_t comm,
    ncclUniqueId* uniqueId) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommGetUniqueId(comm, uniqueId);
}

ncclResult_t DefaultNcclApi::commGrow(
    ncclComm_t comm,
    int nRanks,
    const ncclUniqueId* uniqueId,
    int rank,
    ncclComm_t* newcomm,
    ncclConfig_t* config) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommGrow(comm, nRanks, uniqueId, rank, newcomm, config);
}

ncclResult_t DefaultNcclApi::commRegister(
    ncclComm_t comm,
    void* buffer,
    size_t size,
    void** handle) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommRegister(comm, buffer, size, handle);
}

ncclResult_t DefaultNcclApi::commDeregister(ncclComm_t comm, void* handle) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommDeregister(comm, handle);
}

ncclResult_t DefaultNcclApi::send(
    const void* sendbuff,
    size_t count,
    ncclDataType_t datatype,
    int peer,
    ncclComm_t comm,
    cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclSend(sendbuff, count, datatype, peer, comm, stream);
}

ncclResult_t DefaultNcclApi::recv(
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    int peer,
    ncclComm_t comm,
    cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclRecv(recvbuff, count, datatype, peer, comm, stream);
}

ncclResult_t DefaultNcclApi::broadcast(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    int root,
    ncclComm_t comm,
    cudaStream_t stream,
    const MaterializedCollectiveConfig&) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream);
}

ncclResult_t DefaultNcclApi::bcast(
    void* buff,
    size_t count,
    ncclDataType_t datatype,
    int root,
    ncclComm_t comm,
    cudaStream_t stream,
    const MaterializedCollectiveConfig&) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclBcast(buff, count, datatype, root, comm, stream);
}

ncclResult_t DefaultNcclApi::allReduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    ncclComm_t comm,
    cudaStream_t stream,
    const MaterializedCollectiveConfig&) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream);
}

ncclResult_t DefaultNcclApi::reduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    int root,
    ncclComm_t comm,
    cudaStream_t stream,
    const MaterializedCollectiveConfig&) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclReduce(
      sendbuff, recvbuff, count, datatype, op, root, comm, stream);
}

ncclResult_t DefaultNcclApi::allGather(
    const void* sendbuff,
    void* recvbuff,
    size_t sendcount,
    ncclDataType_t datatype,
    ncclComm_t comm,
    cudaStream_t stream,
    const MaterializedCollectiveConfig&) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclAllGather(sendbuff, recvbuff, sendcount, datatype, comm, stream);
}

ncclResult_t DefaultNcclApi::reduceScatter(
    const void* sendbuff,
    void* recvbuff,
    size_t recvcount,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    ncclComm_t comm,
    cudaStream_t stream,
    const MaterializedCollectiveConfig&) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclReduceScatter(
      sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
}

ncclResult_t DefaultNcclApi::allToAll(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclComm_t comm,
    cudaStream_t stream,
    const MaterializedCollectiveConfig&) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclAlltoAll(sendbuff, recvbuff, count, datatype, comm, stream);
}

ncclResult_t DefaultNcclApi::gather(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    int root,
    ncclComm_t comm,
    cudaStream_t stream,
    const MaterializedCollectiveConfig& config) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 3) && !defined(USE_ROCM)
  std::lock_guard<std::mutex> lock(api_mutex_);
#ifdef NCCL2_HAS_COLL_CONFIG
  if (config.data != nullptr) {
    return ncclGatherConfig(
        sendbuff,
        recvbuff,
        count,
        datatype,
        root,
        comm,
        stream,
        getCollConfig(config));
  }
#else
  if (config.data != nullptr) {
    return ncclInvalidUsage;
  }
#endif
  return ncclGather(sendbuff, recvbuff, count, datatype, root, comm, stream);
#else
  std::ignore =
      std::tie(sendbuff, recvbuff, count, datatype, root, comm, stream, config);
  return ncclInvalidUsage;
#endif
}

ncclResult_t DefaultNcclApi::groupStart() {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclGroupStart();
}

ncclResult_t DefaultNcclApi::groupEnd() {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclGroupEnd();
}

#ifdef NCCL_SIM_INFO_INITIALIZER
ncclResult_t DefaultNcclApi::groupSimulateEnd(ncclSimInfo_t* simInfo) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclGroupSimulateEnd(simInfo);
}
#endif

ncclResult_t DefaultNcclApi::commUserRank(ncclComm_t comm, int* myRank) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommUserRank(comm, myRank);
}

ncclResult_t DefaultNcclApi::commCount(ncclComm_t comm, int* count) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommCount(comm, count);
}

ncclResult_t DefaultNcclApi::redOpCreatePreMulSum(
    ncclRedOp_t* op,
    void* scalar,
    ncclDataType_t datatype,
    ncclScalarResidence_t residence,
    ncclComm_t comm) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclRedOpCreatePreMulSum(op, scalar, datatype, residence, comm);
}

ncclResult_t DefaultNcclApi::redOpDestroy(ncclRedOp_t op, ncclComm_t comm) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclRedOpDestroy(op, comm);
}

ncclResult_t DefaultNcclApi::memAlloc(void** buff, size_t size) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclMemAlloc(buff, size);
}

ncclResult_t DefaultNcclApi::memFree(void* buff) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclMemFree(buff);
}

ncclResult_t DefaultNcclApi::setEncryptionPsk(const char* psk) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 32, 3) && !defined(USE_ROCM)
  ncclEncryptionConfig_t config = NCCL_ENCRYPTION_CONFIG_INITIALIZER;
  if (psk != nullptr) {
    config.mode = NCCL_ENCRYPTION_MODE_PSK;
    config.psk = psk;
  }
  return ncclSetEncryption(&config);
#else
  std::ignore = psk;
  TC_LOG(ERROR) << "NCCL version " << NCCL_VERSION_CODE
                << " does not support ncclSetEncryption API";
  return ncclInvalidUsage;
#endif
}

ncclResult_t DefaultNcclApi::commSuspend(ncclComm_t comm, int flags) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommSuspend(comm, flags);
}

ncclResult_t DefaultNcclApi::commResume(ncclComm_t comm) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommResume(comm);
}

ncclResult_t DefaultNcclApi::commMemStats(
    ncclComm_t comm,
    int stat,
    uint64_t* value) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommMemStats(comm, static_cast<ncclCommMemStat_t>(stat), value);
}

ncclResult_t DefaultNcclApi::commWindowRegister(
    ncclComm_t comm,
    void* buffer,
    size_t size,
    ncclWindow_t* win,
    int winFlags) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommWindowRegister(comm, buffer, size, win, winFlags);
}

ncclResult_t DefaultNcclApi::commWindowDeregister(
    ncclComm_t comm,
    ncclWindow_t win) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclCommWindowDeregister(comm, win);
}

ncclResult_t DefaultNcclApi::winGetUserPtr(
    ncclComm_t comm,
    ncclWindow_t win,
    void** outUserPtr) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclWinGetUserPtr(comm, win, outUserPtr);
}

ncclResult_t DefaultNcclApi::putSignal(
    const void* localbuff,
    size_t count,
    ncclDataType_t datatype,
    int peer,
    ncclWindow_t peerWin,
    size_t peerWinOffset,
    int sigIdx,
    int ctx,
    unsigned int flags,
    ncclComm_t comm,
    cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclPutSignal(
      localbuff,
      count,
      datatype,
      peer,
      peerWin,
      peerWinOffset,
      sigIdx,
      ctx,
      flags,
      comm,
      stream);
}

ncclResult_t DefaultNcclApi::signal(
    int peer,
    int sigIdx,
    int ctx,
    unsigned int flags,
    ncclComm_t comm,
    cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return ncclSignal(peer, sigIdx, ctx, flags, comm, stream);
}

ncclResult_t DefaultNcclApi::waitSignal(
    int peer,
    int sigIdx,
    int ctx,
    int opCnt,
    ncclComm_t comm,
    cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ncclWaitSignalDesc_t desc;
  desc.opCnt = opCnt;
  desc.peer = peer;
  desc.sigIdx = sigIdx;
  desc.ctx = ctx;
  return ncclWaitSignal(1, &desc, comm, stream);
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
