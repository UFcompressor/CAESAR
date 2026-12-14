#include "nglr.h"
#include "nglr_codec.h"

#if defined(USE_CUDA) && defined(ENABLE_NVCOMP)
#include "gpu_lossess.h"
#include <c10/cuda/CUDAGuard.h>
#endif

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <zstd.h>

namespace nglr {
namespace {

constexpr std::array<char, 8> kMagic{{'N', 'G', 'L', 'R', 'M', 'E', 'M', '1'}};
constexpr uint32_t kZstdVersion = 1;
constexpr uint32_t kCudaNvcompVersion = 2;

bool use_nvcomp(torch::Device device) {
#if defined(USE_CUDA) && defined(ENABLE_NVCOMP)
  return device.is_cuda();
#else
  (void)device;
  return false;
#endif
}

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error("nglr: " + message);
}

void require(bool condition, const std::string &message) {
  if (!condition)
    fail(message);
}

class ByteWriter {
public:
  template <class T> void put(const T &value) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "binary field required");
    const auto *bytes = reinterpret_cast<const uint8_t *>(&value);
    bytes_.insert(bytes_.end(), bytes, bytes + sizeof(T));
  }
  void put_bytes(const void *data, size_t count) {
    const auto *bytes = static_cast<const uint8_t *>(data);
    bytes_.insert(bytes_.end(), bytes, bytes + count);
  }
  std::vector<uint8_t> take() { return std::move(bytes_); }

private:
  std::vector<uint8_t> bytes_;
};

class ByteReader {
public:
  explicit ByteReader(const std::vector<uint8_t> &bytes) : bytes_(bytes) {}
  template <class T> T get() {
    static_assert(std::is_trivially_copyable<T>::value,
                  "binary field required");
    need(sizeof(T));
    T value;
    std::memcpy(&value, bytes_.data() + pos_, sizeof(T));
    pos_ += sizeof(T);
    return value;
  }
  const uint8_t *read(size_t count) {
    need(count);
    const auto *data = bytes_.data() + pos_;
    pos_ += count;
    return data;
  }
  bool at_end() const { return pos_ == bytes_.size(); }

private:
  void need(size_t count) const {
    if (count > bytes_.size() - pos_)
      fail("truncated in-memory correction payload");
  }
  const std::vector<uint8_t> &bytes_;
  size_t pos_ = 0;
};

uint32_t read_version(ByteReader &reader) {
  require(std::memcmp(reader.read(kMagic.size()), kMagic.data(),
                      kMagic.size()) == 0,
          "bad correction payload magic");
  const auto version = reader.get<uint32_t>();
  require(version == kZstdVersion || version == kCudaNvcompVersion,
          "unsupported correction payload version");
  return version;
}

std::vector<uint8_t> zstd_compress(const std::vector<uint8_t> &source,
                                   int level) {
  const size_t bound = ZSTD_compressBound(source.size());
  std::vector<uint8_t> out(bound);
  const size_t written = ZSTD_compress(out.data(), out.size(), source.data(),
                                       source.size(), level);
  if (ZSTD_isError(written))
    fail(std::string("zstd compression failed: ") + ZSTD_getErrorName(written));
  out.resize(written);
  return out;
}

std::vector<uint8_t> zstd_decompress(const uint8_t *source, size_t source_size,
                                     size_t output_size) {
  std::vector<uint8_t> out(output_size);
  const size_t written =
      ZSTD_decompress(out.data(), out.size(), source, source_size);
  if (ZSTD_isError(written) || written != output_size)
    fail("zstd decompression failed or produced an unexpected size");
  return out;
}

struct BlockSlice {
  int64_t b, c, t0, t1, h0, h1, w0, w1;
};

std::vector<BlockSlice> block_slices(const torch::Tensor &x,
                                     const NGLRMeta &meta) {
  require(x.dim() == 5, "expected a 5-D [B,C,T,H,W] tensor");
  require(meta.block_t > 0 && meta.block_h > 0 && meta.block_w > 0,
          "block dimensions must be positive");
  std::vector<BlockSlice> out;
  for (int64_t b = 0; b < x.size(0); ++b)
    for (int64_t c = 0; c < x.size(1); ++c)
      for (int64_t t = 0; t < x.size(2); t += meta.block_t)
        for (int64_t h = 0; h < x.size(3); h += meta.block_h)
          for (int64_t w = 0; w < x.size(4); w += meta.block_w)
            out.push_back({b, c, t, std::min(t + meta.block_t, x.size(2)), h,
                           std::min(h + meta.block_h, x.size(3)), w,
                           std::min(w + meta.block_w, x.size(4))});
  return out;
}

torch::Tensor slice_block(const torch::Tensor &x, const BlockSlice &s) {
  using torch::indexing::Slice;
  return x
      .index({Slice(s.b, s.b + 1), Slice(s.c, s.c + 1), Slice(s.t0, s.t1),
              Slice(s.h0, s.h1), Slice(s.w0, s.w1)})
      .contiguous();
}

void put_block(torch::Tensor &x, const BlockSlice &s,
               const torch::Tensor &block) {
  using torch::indexing::Slice;
  x.index_put_({Slice(s.b, s.b + 1), Slice(s.c, s.c + 1), Slice(s.t0, s.t1),
                Slice(s.h0, s.h1), Slice(s.w0, s.w1)},
               block);
}

using Diagonal = std::array<torch::Tensor, 3>;
std::vector<Diagonal> diagonal_indices(int64_t t_size, int64_t h_size,
                                       int64_t w_size) {
  std::vector<Diagonal> result;
  const auto options = torch::TensorOptions().dtype(torch::kInt64);
  for (int64_t sum = 0; sum <= t_size + h_size + w_size - 3; ++sum) {
    std::vector<int64_t> ts, hs, ws;
    for (int64_t t = std::max<int64_t>(0, sum - (h_size - 1) - (w_size - 1));
         t <= std::min(t_size - 1, sum); ++t) {
      for (int64_t h = std::max<int64_t>(0, sum - t - (w_size - 1));
           h <= std::min(h_size - 1, sum - t); ++h) {
        ts.push_back(t);
        hs.push_back(h);
        ws.push_back(sum - t - h);
      }
    }
    if (!ts.empty())
      result.push_back({torch::tensor(ts, options), torch::tensor(hs, options),
                        torch::tensor(ws, options)});
  }
  return result;
}

torch::Tensor gather_with_zero_boundary(const torch::Tensor &qhat,
                                        const torch::Tensor &ts,
                                        const torch::Tensor &hs,
                                        const torch::Tensor &ws) {
  using torch::indexing::Slice;
  const auto valid = (ts >= 0) & (hs >= 0) & (ws >= 0);
  auto values =
      qhat.index({Slice(), ts.clamp_min(0), hs.clamp_min(0), ws.clamp_min(0)});
  return values * valid.to(values.dtype()).unsqueeze(0);
}

std::pair<torch::Tensor, torch::Tensor>
lorenzo_context(const torch::Tensor &qhat, const torch::Tensor &ts,
                const torch::Tensor &hs, const torch::Tensor &ws,
                double scale) {
  const auto v1 = gather_with_zero_boundary(qhat, ts - 1, hs, ws);
  const auto v2 = gather_with_zero_boundary(qhat, ts, hs - 1, ws);
  const auto v3 = gather_with_zero_boundary(qhat, ts, hs, ws - 1);
  const auto v4 = gather_with_zero_boundary(qhat, ts - 1, hs - 1, ws);
  const auto v5 = gather_with_zero_boundary(qhat, ts - 1, hs, ws - 1);
  const auto v6 = gather_with_zero_boundary(qhat, ts, hs - 1, ws - 1);
  const auto v7 = gather_with_zero_boundary(qhat, ts - 1, hs - 1, ws - 1);
  const auto prediction = v1 + v2 + v3 - v4 - v5 - v6 + v7;
  auto context = torch::stack({v1, v2, v3, v4, v5, v6, v7, prediction}, 2)
                     .to(torch::kFloat32);
  return {context / std::max(scale, 1.0), prediction};
}

torch::Tensor gather_recons_features(const torch::Tensor &features,
                                     const torch::Tensor &ts,
                                     const torch::Tensor &hs,
                                     const torch::Tensor &ws) {
  using torch::indexing::Slice;
  const int64_t channels = features.size(1);
  return features.index({Slice(), Slice(), ts, hs, ws})
      .permute({0, 2, 1})
      .contiguous()
      .view({-1, channels, 1, 1, 1});
}

torch::Tensor checked_reference(const torch::Tensor &prediction) {
  require(
      torch::isfinite(prediction).all().item<bool>() &&
          prediction.abs().max().item<double>() <=
              static_cast<double>(INT32_MAX) * 8,
      "neural predictor is nonfinite or outside the supported integer range");
  return prediction.round().to(torch::kInt64);
}

torch::Tensor strict_delta_encode(const NGLRModel &model,
                                  const torch::Tensor &q_block,
                                  const torch::Tensor &recons_block,
                                  const NGLRMeta &meta) {
  using torch::indexing::Slice;
  const auto device = model.device();
  const int64_t nb = q_block.size(0), t = q_block.size(2), h = q_block.size(3),
                w = q_block.size(4);
  const auto target = q_block.index({Slice(), 0}).to(device, torch::kInt64);
  auto qhat =
      torch::zeros({nb, t, h, w},
                   torch::TensorOptions().dtype(torch::kInt64).device(device));
  auto delta = torch::zeros_like(qhat);
  const auto features =
      model.encode_recons(recons_block.to(device, torch::kFloat32));
  for (const auto &diagonal : diagonal_indices(t, h, w)) {
    const auto ts = diagonal[0].to(device), hs = diagonal[1].to(device),
               ws = diagonal[2].to(device);
    const auto context_and_prediction =
        lorenzo_context(qhat, ts, hs, ws, meta.q_context_scale);
    const auto context = context_and_prediction.first.reshape({-1, 8, 1, 1, 1});
    const auto reference = checked_reference(
        context_and_prediction.second.to(torch::kFloat64) +
        model.forward_from_recons_feature(
                 gather_recons_features(features, ts, hs, ws), context)
                .reshape({nb, -1})
                .to(torch::kFloat64) *
            meta.delta_scale);
    const auto d = target.index({Slice(), ts, hs, ws}) - reference;
    delta.index_put_({Slice(), ts, hs, ws}, d);
    qhat.index_put_({Slice(), ts, hs, ws}, reference + d);
  }
  require(torch::equal(qhat, target),
          "strict encoder reconstruction check failed");
  require(delta.min().item<int64_t>() >= INT32_MIN &&
              delta.max().item<int64_t>() <= INT32_MAX,
          "neural residual exceeds int32 bitplane range");
  return delta.to(torch::kInt32).contiguous();
}

torch::Tensor strict_delta_decode(const NGLRModel &model,
                                  const torch::Tensor &delta_block,
                                  const torch::Tensor &recons_block,
                                  const NGLRMeta &meta) {
  using torch::indexing::Slice;
  const auto device = model.device();
  const int64_t nb = delta_block.size(0), t = delta_block.size(1),
                h = delta_block.size(2), w = delta_block.size(3);
  const auto delta = delta_block.to(device, torch::kInt64);
  auto qhat =
      torch::zeros({nb, t, h, w},
                   torch::TensorOptions().dtype(torch::kInt64).device(device));
  const auto features =
      model.encode_recons(recons_block.to(device, torch::kFloat32));
  for (const auto &diagonal : diagonal_indices(t, h, w)) {
    const auto ts = diagonal[0].to(device), hs = diagonal[1].to(device),
               ws = diagonal[2].to(device);
    const auto context_and_prediction =
        lorenzo_context(qhat, ts, hs, ws, meta.q_context_scale);
    const auto context = context_and_prediction.first.reshape({-1, 8, 1, 1, 1});
    const auto reference = checked_reference(
        context_and_prediction.second.to(torch::kFloat64) +
        model.forward_from_recons_feature(
                 gather_recons_features(features, ts, hs, ws), context)
                .reshape({nb, -1})
                .to(torch::kFloat64) *
            meta.delta_scale);
    qhat.index_put_({Slice(), ts, hs, ws},
                    reference + delta.index({Slice(), ts, hs, ws}));
  }
  require(qhat.min().item<int64_t>() >= INT32_MIN &&
              qhat.max().item<int64_t>() <= INT32_MAX,
          "decoded residual exceeds int32 range");
  return qhat.to(torch::kInt32).contiguous();
}

struct EncodedBlock {
  uint32_t bits;
  uint64_t values;
  std::vector<std::vector<uint8_t>> streams;
};

uint32_t bit_width(uint32_t max_value) {
  uint32_t bits = 1;
  while (bits < 32 && (max_value >> bits) != 0)
    ++bits;
  return bits;
}

EncodedBlock encode_bitplanes(const torch::Tensor &delta, int level,
                              NGLREncodeStats &stats) {
  const uint64_t count = static_cast<uint64_t>(delta.numel());
#if defined(USE_CUDA) && defined(ENABLE_NVCOMP)
  if (use_nvcomp(delta.device())) {
    c10::cuda::CUDAGuard guard(delta.device());
    const auto zz = detail::zigzag(delta);
    // Only read block statistics and the final compressed streams on host.
    const auto summary =
        torch::stack(
            {zz.max(), delta.to(torch::kInt64).abs().sum(), delta.eq(0).sum()})
            .cpu();
    const auto *s = summary.data_ptr<int64_t>();
    const auto bits = bit_width(static_cast<uint32_t>(s[0]));
    stats.delta_abs_mean += static_cast<double>(s[1]);
    stats.delta_zero_count += s[2];
    const auto compressed =
        nvcomp_batch_compress(detail::pack_planes(zz, bits));
    EncodedBlock result{bits, count, {}};
    result.streams.reserve(bits);
    for (const auto &plane : compressed) {
      stats.uncompressed_bitplane_bytes += plane.rawBytes;
      const auto *p = plane.compressed.data_ptr<uint8_t>();
      result.streams.emplace_back(p, p + plane.compressed.numel());
    }
    return result;
  }
#endif
  const auto flat = delta.cpu().contiguous().view({-1});
  const auto *values = flat.data_ptr<int32_t>();
  uint32_t max_value = 0;
  for (uint64_t i = 0; i < count; ++i) {
    const uint32_t zigzag = (static_cast<uint32_t>(values[i]) << 1) ^
                            static_cast<uint32_t>(values[i] >> 31);
    max_value = std::max(max_value, zigzag);
    stats.delta_abs_mean += std::abs(static_cast<double>(values[i]));
    stats.delta_zero_count += values[i] == 0;
  }
  const auto bit_count = bit_width(max_value);
  const uint64_t bytes_per_plane = (count + 7) / 8;
  EncodedBlock result{bit_count, count, {}};
  result.streams.reserve(bit_count);
  for (uint32_t bit = 0; bit < bit_count; ++bit) {
    std::vector<uint8_t> packed(bytes_per_plane, 0);
    for (uint64_t i = 0; i < count; ++i) {
      const uint32_t zigzag = (static_cast<uint32_t>(values[i]) << 1) ^
                              static_cast<uint32_t>(values[i] >> 31);
      packed[i / 8] |= static_cast<uint8_t>(((zigzag >> bit) & 1U) << (i % 8));
    }
    stats.uncompressed_bitplane_bytes += packed.size();
    result.streams.push_back(zstd_compress(packed, level));
  }
  return result;
}

torch::Tensor decode_bitplanes(ByteReader &reader, int64_t t, int64_t h,
                               int64_t w, uint32_t version,
                               torch::Device device) {
  const uint32_t bits = reader.get<uint32_t>();
  const uint64_t count = reader.get<uint64_t>();
  require(bits >= 1 && bits <= 32, "invalid bit count in correction payload");
  require(count == static_cast<uint64_t>(t * h * w),
          "block value count does not match its dimensions");
  const size_t raw_size = static_cast<size_t>((count + 7) / 8);
  std::vector<const uint8_t *> streams(bits);
  std::vector<size_t> sizes(bits);
  for (uint32_t bit = 0; bit < bits; ++bit) {
    const uint64_t compressed_size = reader.get<uint64_t>();
    require(compressed_size > 0 &&
                compressed_size <= std::numeric_limits<size_t>::max(),
            "invalid compressed stream size");
    sizes[bit] = static_cast<size_t>(compressed_size);
    streams[bit] = reader.read(sizes[bit]);
  }
#if defined(USE_CUDA) && defined(ENABLE_NVCOMP)
  if (version == kCudaNvcompVersion) {
    c10::cuda::CUDAGuard guard(device);
    auto packed = nvcomp_batch_decompress(streams, sizes,
                                          std::vector<size_t>(bits, raw_size));
    // The shared nvCOMP helper returns host buffers. Upload all packed
    // planes for this block together, then unpack and predict on CUDA.
    auto host = torch::empty(
        {static_cast<int64_t>(bits), static_cast<int64_t>(raw_size)},
        torch::kUInt8);
    for (uint32_t bit = 0; bit < bits; ++bit) {
      require(packed[bit].size() == raw_size, "invalid nvCOMP plane size");
      std::memcpy(host.data_ptr<uint8_t>() + bit * raw_size, packed[bit].data(),
                  raw_size);
    }
    return detail::unpack_planes(host.to(device), count).view({t, h, w});
  }
#endif
  require(version == kZstdVersion, "CUDA correction requires nvCOMP");
  std::vector<uint32_t> zigzag(count, 0);
  for (uint32_t bit = 0; bit < bits; ++bit) {
    const auto packed = zstd_decompress(streams[bit], sizes[bit], raw_size);
    // Decode into the same logical element order used by encode.  This is the
    // important bitplane fix: each decoded bit is ORed into zigzag[i], not a
    // discarded temporary tensor/view.
    for (uint64_t i = 0; i < count; ++i)
      zigzag[i] |= static_cast<uint32_t>((packed[i / 8] >> (i % 8)) & 1U)
                   << bit;
  }
  auto output =
      torch::empty({t, h, w}, torch::TensorOptions().dtype(torch::kInt32));
  auto *decoded = output.data_ptr<int32_t>();
  for (uint64_t i = 0; i < count; ++i)
    decoded[i] =
        static_cast<int32_t>((zigzag[i] >> 1) ^ (0U - (zigzag[i] & 1U)));
  return output.to(device);
}

void write_header(ByteWriter &writer, const torch::Tensor &x,
                  const NGLRMeta &meta, uint64_t blocks, int zstd_level,
                  uint32_t version) {
  writer.put_bytes(kMagic.data(), kMagic.size());
  writer.put(version);
  writer.put(meta.x_mean);
  writer.put(meta.scale);
  writer.put(meta.step);
  writer.put(meta.q_context_scale);
  writer.put(meta.delta_scale);
  writer.put(meta.block_t);
  writer.put(meta.block_h);
  writer.put(meta.block_w);
  for (int i = 0; i < 5; ++i)
    writer.put(x.size(i));
  writer.put(blocks);
  writer.put(static_cast<int32_t>(zstd_level));
}

void check_header(ByteReader &reader, const torch::Tensor &recons,
                  const NGLRMeta &meta) {
  const double x_mean = reader.get<double>(), scale = reader.get<double>(),
               step = reader.get<double>();
  const double q_context_scale = reader.get<double>(),
               delta_scale = reader.get<double>();
  const int64_t bt = reader.get<int64_t>(), bh = reader.get<int64_t>(),
                bw = reader.get<int64_t>();
  require(x_mean == meta.x_mean && scale == meta.scale && step == meta.step &&
              q_context_scale == meta.q_context_scale &&
              delta_scale == meta.delta_scale && bt == meta.block_t &&
              bh == meta.block_h && bw == meta.block_w,
          "payload metadata differs from the loaded model metadata");
  for (int i = 0; i < 5; ++i)
    require(reader.get<int64_t>() == recons.size(i),
            "recons shape differs from correction payload");
}

} // namespace

torch::Device detail::encoding_device(torch::Device model_device) {
  return use_nvcomp(model_device) ? model_device : torch::Device(torch::kCPU);
}

torch::Device detail::decoding_device(torch::Device model_device,
                                      const std::vector<uint8_t> &correction) {
  ByteReader reader(correction);
  if (correction.empty() || read_version(reader) == kZstdVersion)
    return torch::Device(torch::kCPU);
  require(use_nvcomp(model_device),
          "CUDA correction requires a CUDA model and nvCOMP");
  return model_device;
}

void validate_meta(const NGLRMeta &meta) {
  require(std::isfinite(meta.x_mean), "x_mean must be finite");
  require(std::isfinite(meta.scale) && meta.scale > 0.0,
          "scale must be finite and positive");
  require(std::isfinite(meta.step) && meta.step > 0.0,
          "step must be finite and positive");
  require(std::isfinite(meta.q_context_scale) && meta.q_context_scale > 0.0,
          "q_context_scale must be finite and positive");
  require(std::isfinite(meta.delta_scale) && meta.delta_scale > 0.0,
          "delta_scale must be finite and positive");
  require(meta.block_t > 0 && meta.block_h > 0 && meta.block_w > 0,
          "block dimensions must be positive");
}

template <typename BlockSource>
NGLREncodeStats encode_blocks(const torch::Tensor &shape_tensor,
                              const NGLRModel &model, const NGLRMeta &meta,
                              std::vector<uint8_t> &correction_out,
                              int zstd_level, BlockSource block_source) {
  const auto slices = block_slices(shape_tensor, meta);
  ByteWriter writer;
  write_header(writer, shape_tensor, meta, slices.size(), zstd_level,
               use_nvcomp(model.device()) ? kCudaNvcompVersion : kZstdVersion);
  NGLREncodeStats stats;
  for (const auto &slice : slices) {
    auto [q, recons_norm] = block_source(slice);
    const auto delta = strict_delta_encode(model, q, recons_norm, meta);
    const auto encoded = encode_bitplanes(delta, zstd_level, stats);
    writer.put(slice.t1 - slice.t0);
    writer.put(slice.h1 - slice.h0);
    writer.put(slice.w1 - slice.w0);
    writer.put(encoded.bits);
    writer.put(encoded.values);
    for (const auto &stream : encoded.streams) {
      writer.put(static_cast<uint64_t>(stream.size()));
      writer.put_bytes(stream.data(), stream.size());
    }
    ++stats.block_count;
  }
  correction_out = writer.take();
  stats.correction_bytes = correction_out.size();
  const uint64_t all_values = static_cast<uint64_t>(shape_tensor.numel());
  if (all_values != 0)
    stats.delta_abs_mean /= static_cast<double>(all_values);
  return stats;
}

NGLREncodeStats nglr_encode(const torch::Tensor &original,
                            const torch::Tensor &recons, const NGLRModel &model,
                            const NGLRMeta &meta,
                            std::vector<uint8_t> &correction_out,
                            int zstd_level) {
  validate_meta(meta);
  require(original.defined() && recons.defined() &&
              original.sizes() == recons.sizes(),
          "original and recons must be defined tensors with identical shape");
  require(original.dim() == 5, "original and recons must be 5-D [B,C,T,H,W]");
  // Normalize and quantize one block at a time for standalone callers.
  return encode_blocks(
      original, model, meta, correction_out, zstd_level,
      [&](const BlockSlice &slice) {
        const auto original_norm =
            ((slice_block(original, slice).to(model.device(), torch::kFloat32) -
              meta.x_mean) /
             meta.scale);
        const auto recons_norm =
            ((slice_block(recons, slice).to(model.device(), torch::kFloat32) -
              meta.x_mean) /
             meta.scale);
        const auto rounded =
            torch::round((original_norm - recons_norm) / meta.step);
        require(torch::isfinite(rounded).all().item<bool>() &&
                    rounded.to(torch::kFloat64).abs().max().item<double>() <=
                        INT32_MAX,
                "quantized residual exceeds int32 range");
        return std::make_pair(rounded.to(torch::kInt32), recons_norm);
      });
}

NGLREncodeStats
nglr_encode_quantized(const torch::Tensor &q, const torch::Tensor &recons_norm,
                      const NGLRModel &model, const NGLRMeta &meta,
                      std::vector<uint8_t> &correction_out, int zstd_level) {
  validate_meta(meta);
  require(q.defined() && recons_norm.defined() &&
              q.sizes() == recons_norm.sizes() && q.dim() == 5 &&
              q.scalar_type() == torch::kInt32 &&
              recons_norm.scalar_type() == torch::kFloat32,
          "invalid prequantized correction fields");
  return encode_blocks(q, model, meta, correction_out, zstd_level,
                       [&](const BlockSlice &slice) {
                         return std::make_pair(slice_block(q, slice),
                                               slice_block(recons_norm, slice));
                       });
}

torch::Tensor nglr_decode(const torch::Tensor &recons, const NGLRModel &model,
                          const NGLRMeta &meta,
                          const std::vector<uint8_t> &correction) {
  validate_meta(meta);
  require(recons.defined() && recons.dim() == 5,
          "recons must be a defined 5-D [B,C,T,H,W] tensor");
  ByteReader reader(correction);
  const auto version = read_version(reader);
  const auto device = model.device();
  require(version != kCudaNvcompVersion || use_nvcomp(device),
          "CUDA correction requires a CUDA predictor and nvCOMP");
  check_header(reader, recons, meta);
  const uint64_t block_count = reader.get<uint64_t>();
  (void)reader.get<int32_t>(); // producer's zstd level is informational.
  const auto recons_norm =
      ((recons.to(device, torch::kFloat32) - meta.x_mean) / meta.scale)
          .contiguous();
  auto qhat =
      torch::empty(recons.sizes(), recons_norm.options().dtype(torch::kInt32));
  const auto slices = block_slices(qhat, meta);
  require(block_count == slices.size(),
          "payload block count does not match tensor shape/metadata");
  for (const auto &slice : slices) {
    const int64_t t = reader.get<int64_t>(), h = reader.get<int64_t>(),
                  w = reader.get<int64_t>();
    require(t == slice.t1 - slice.t0 && h == slice.h1 - slice.h0 &&
                w == slice.w1 - slice.w0,
            "payload block dimensions do not match expected block layout");
    const auto delta =
        decode_bitplanes(reader, t, h, w, version, device).unsqueeze(0);
    put_block(
        qhat, slice,
        strict_delta_decode(model, delta, slice_block(recons_norm, slice), meta)
            .unsqueeze(1));
  }
  require(reader.at_end(), "trailing bytes in correction payload");
  return ((recons_norm + qhat.to(torch::kFloat32) * meta.step) * meta.scale +
          meta.x_mean)
      .to(recons.device(), recons.scalar_type());
}

} // namespace nglr
