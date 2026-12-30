// Manual GPU test. Link with the Cargo-built CUDA archive, cuBLAS and cudart.
// Exercise both tail graphs under queued H2D and D2H traffic without a Checkpoint.
#include <cstdio>
#include <stdexcept>

#include "cuda_engine_state.h"

namespace {
constexpr unsigned kDim = 2048;
constexpr unsigned kRows = 257;

int32_t fill_row(void*, const uint32_t* ids, size_t n, uint32_t, uint16_t* row) {
  if (n != 1) return -1;
  for (unsigned j = 0; j < kDim; ++j) row[j] = static_cast<uint16_t>(ids[0] + j);
  return 0;
}

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}  // namespace

int main() {
  erallm::VramTracker tracker;
  erallm::AsyncPleCudaStreamer ple;
  ple.init(&tracker, nullptr, fill_row, kDim);
  cudaStream_t stream;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  erallm::PinnedBuf<uint16_t> rows;
  rows.alloc(kRows * kDim);
  uint16_t* output = nullptr;
  constexpr size_t bytes = kDim * sizeof(uint16_t);
  check(cudaMalloc(&output, bytes));
  cudaGraphExec_t tails[2]{};
  for (int slot = 0; slot < 2; ++slot) {
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(cudaMemcpyAsync(output, ple.dev_buf_ptr(slot), bytes, cudaMemcpyDeviceToDevice, stream));
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&tails[slot], graph, 0));
    check(cudaGraphDestroy(graph));
  }
  for (bool graph : {false, true}) {
    ple.sync_and_reset_slots();
    for (unsigned i = 0; i < kRows; ++i) {
      // Queue independent work first, as Decode does for Layer 0.
      check(cudaMemsetAsync(output, 0xff, bytes, stream));
      const int slot = ple.enqueue_token(i);
      if (slot != static_cast<int>(i % 2)) throw std::runtime_error("unexpected PLE slot");
      const auto* src = ple.acquire_on_compute_stream(slot, stream);
      if (graph) {
        check(cudaGraphLaunch(tails[slot], stream));
      } else {
        check(cudaMemcpyAsync(output, src, bytes, cudaMemcpyDeviceToDevice, stream));
      }
      ple.mark_consumed(slot, stream);
      check(cudaMemcpyAsync(rows.ptr() + i * kDim, output, bytes, cudaMemcpyDeviceToHost, stream));
    }
    check(cudaStreamSynchronize(stream));
    for (unsigned i = 0; i < kRows; ++i) {
      for (unsigned j = 0; j < kDim; ++j) {
        if (rows.ptr()[i * kDim + j] != i + j) throw std::runtime_error("stale PLE data");
      }
    }
    std::printf("%s: %u PLE rows passed\n", graph ? "graph" : "eager", kRows);
  }
  for (auto tail : tails) check(cudaGraphExecDestroy(tail));
  check(cudaFree(output));
  check(cudaStreamDestroy(stream));
}
