#pragma once

#include <torch/torch.h>

namespace nglr::detail {

// CAESAR historically used the CPU predictor even for CUDA training.
// Choose the decoder from the saved stream, not just the current build.
torch::Device encoding_device(torch::Device model_device);
torch::Device decoding_device(torch::Device model_device,
                              const std::vector<uint8_t> &correction);

// Each row packs the same bit from eight consecutive zigzag values per byte.
// Keep intermediates wide enough for the full unsigned 32-bit range.
inline torch::Tensor zigzag(const torch::Tensor &delta) {
  auto d = delta.flatten().to(torch::kInt64);
  return torch::bitwise_xor(d * 2, torch::bitwise_right_shift(d, 31));
}

inline std::vector<torch::Tensor> pack_planes(const torch::Tensor &zz,
                                              int64_t bits) {
  const int64_t bytes = (zz.numel() + 7) / 8;
  auto padded = zz;
  if (zz.numel() % 8) {
    padded = torch::zeros({bytes * 8}, zz.options());
    padded.narrow(0, 0, zz.numel()).copy_(zz);
  }
  const auto shifts = torch::arange(8, zz.options());
  std::vector<torch::Tensor> planes;
  planes.reserve(bits);
  // As in LBRC, process one plane at a time to bound scratch space.
  // Each output has its own allocation for nvCOMP input alignment.
  for (int64_t bit = 0; bit < bits; ++bit) {
    auto values = torch::bitwise_right_shift(padded, bit).bitwise_and_(1);
    planes.push_back(torch::bitwise_left_shift(values.view({bytes, 8}), shifts)
                         .sum(-1)
                         .to(torch::kUInt8));
  }
  return planes;
}

inline torch::Tensor unpack_planes(const torch::Tensor &planes, int64_t count) {
  const auto opts = planes.options().dtype(torch::kInt64);
  auto zz = torch::zeros({planes.size(1) * 8}, opts);
  const auto shifts = torch::arange(8, opts);
  for (int64_t bit = 0; bit < planes.size(0); ++bit) {
    auto values = torch::bitwise_right_shift(
                      planes[bit].to(torch::kInt64).unsqueeze(1), shifts)
                      .bitwise_and_(1);
    zz.bitwise_or_(torch::bitwise_left_shift(values.flatten(), bit));
  }
  zz = zz.narrow(0, 0, count);
  return torch::bitwise_xor(torch::bitwise_right_shift(zz, 1),
                            -torch::bitwise_and(zz, 1))
      .to(torch::kInt32);
}
} // namespace nglr::detail
