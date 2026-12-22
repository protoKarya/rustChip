#include "akida_kernel_host.h"

#include <akida/dense.h>
#include <akida/hardware_device.h>
#include <akida/layer.h>
#include <akida/map_constraints.h>
#include <akida/model.h>
#include <akida/sequence.h>
#include <host/hardware_devices.h>

#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

extern "C" {
int snappy_uncompress(const char* compressed, size_t compressed_length,
                      char* uncompressed, size_t* uncompressed_length);
int snappy_uncompressed_length(const char* compressed, size_t compressed_length,
                              size_t* result);
}

namespace {

std::mutex g_mu;
akida::ModelPtr g_model;
uint32_t g_in_elems = 0;
uint32_t g_out_elems = 0;
uint32_t g_inference_clk = 0;

void set_err(char* err, size_t err_len, const std::string& msg) {
  if (!err || err_len == 0) {
    return;
  }
  std::strncpy(err, msg.c_str(), err_len - 1);
  err[err_len - 1] = '\0';
}

struct MapCrit {
  int layers = 0;
  int seqs = 0;
  int passes = 0;
  int nps = 0;
};

MapCrit map_criteria(akida::Model& model) {
  MapCrit c;
  for (const auto& layer : model.get_layers()) {
    if (layer && layer->mapping()) c.layers++;
  }
  c.seqs = static_cast<int>(model.sequences().size());
  for (const auto& seq : model.sequences()) {
    if (!seq) continue;
    c.passes += static_cast<int>(seq->passes().size());
    for (const auto& pass : seq->passes()) {
      if (!pass) continue;
      for (const auto& layer : pass->layers) {
        if (!layer || layer->is_input_layer() || !layer->mapping()) continue;
        auto components = layer->mapping()->components;
        if (components) c.nps += static_cast<int>(components->size());
      }
    }
  }
  return c;
}

bool better_map(const MapCrit* ref, const MapCrit& cur) {
  if (!ref) return true;
  if (ref->layers != cur.layers) return ref->layers < cur.layers;
  if (cur.seqs != ref->seqs) return cur.seqs < ref->seqs;
  if (cur.passes != ref->passes) return cur.passes < ref->passes;
  return ref->nps <= cur.nps;
}

// Python MapMode.AllNps. map(device, hw_only) alone is MapMode.Minimal.
void map_all_nps(akida::Model& model, const akida::DevicePtr& device) {
  akida::MapConstraints constraints(device);
  auto hold = akida::MapConstraintsPtr(&constraints, [](akida::MapConstraints*) {});
  const uint32_t initial = constraints.cnp_max_filters();
  std::unique_ptr<MapCrit> best;
  uint32_t best_split = initial;
  bool splittable = false;
  for (const auto& layer : model.get_layers()) {
    if (layer && layer->is_splittable()) splittable = true;
  }
  if (splittable) {
    try {
      model.map(device, true, hold);
      best.reset(new MapCrit(map_criteria(model)));
    } catch (const std::exception&) {
    }
    uint32_t lo = 0;
    uint32_t hi = initial;
    while (lo + 2 <= hi) {
      uint32_t cur = (lo + hi) / 2;
      constraints.set_cnp_max_filters(cur);
      std::unique_ptr<MapCrit> got;
      try {
        model.map(device, true, hold);
        got.reset(new MapCrit(map_criteria(model)));
      } catch (const std::exception&) {
      }
      if (got && better_map(best.get(), *got)) {
        best = std::move(got);
        best_split = cur;
        hi = cur;
      } else {
        lo = cur;
      }
    }
  }
  constraints.set_cnp_max_filters(best ? best_split : initial);
  model.map(device, true, hold);
}

akida::DevicePtr hardware_device() {
  const auto& devices = akida::get_devices();
  if (devices.empty()) {
    throw std::runtime_error("no Akida hardware device on the kernel path");
  }
  return devices[0];
}

std::vector<uint8_t> inflate_fbz(const uint8_t* fb, size_t fb_len) {
  try {
    auto model = akida::Model::from_buffer(reinterpret_cast<const char*>(fb), fb_len);
    (void)model;
    return std::vector<uint8_t>(fb, fb + fb_len);
  } catch (const std::exception&) {
  }

  size_t last = 0;
  bool any = false;
  for (size_t i = 0; i < fb_len; ++i) {
    if (fb[i] != 0) {
      last = i;
      any = true;
    }
  }
  if (!any) {
    throw std::runtime_error("empty compressed model");
  }

  std::string last_err = "snappy decompress failed";
  for (size_t extra = 0; extra <= 8; ++extra) {
    size_t clen = last + extra;
    if (clen > fb_len) {
      clen = fb_len;
    }
    size_t ulen = 0;
    if (snappy_uncompressed_length(reinterpret_cast<const char*>(fb), clen, &ulen) != 0 ||
        ulen == 0) {
      continue;
    }
    std::vector<uint8_t> out(ulen);
    size_t got = ulen;
    snappy_uncompress(reinterpret_cast<const char*>(fb), clen,
                      reinterpret_cast<char*>(out.data()), &got);
    if (got != ulen) {
      continue;
    }
    try {
      auto model = akida::Model::from_buffer(reinterpret_cast<const char*>(out.data()),
                                             out.size());
      (void)model;
      return out;
    } catch (const std::exception& e) {
      last_err = e.what();
    }
  }
  for (size_t back = 1; back <= 32 && back <= last; ++back) {
    size_t clen = last - back;
    size_t ulen = 0;
    if (snappy_uncompressed_length(reinterpret_cast<const char*>(fb), clen, &ulen) != 0 ||
        ulen == 0 || ulen > 200000000) {
      continue;
    }
    std::vector<uint8_t> out(ulen);
    size_t got = ulen;
    snappy_uncompress(reinterpret_cast<const char*>(fb), clen,
                      reinterpret_cast<char*>(out.data()), &got);
    if (got != ulen) {
      continue;
    }
    try {
      auto model = akida::Model::from_buffer(reinterpret_cast<const char*>(out.data()),
                                             out.size());
      (void)model;
      return out;
    } catch (const std::exception& e) {
      last_err = e.what();
    }
  }
  throw std::runtime_error(last_err);
}

}  // namespace

extern "C" int akida_k_ensure_device(char* err, size_t err_len) {
  std::lock_guard<std::mutex> lock(g_mu);
  try {
    auto dev = hardware_device();
    if (!dev) {
      set_err(err, err_len, "kernel device pointer is null");
      return -1;
    }
    return 0;
  } catch (const std::exception& e) {
    set_err(err, err_len, e.what());
    return -1;
  }
}

extern "C" int akida_k_load(const uint8_t* fb, size_t fb_len, uint32_t* in_elems,
                            uint32_t* out_elems, char* err, size_t err_len) {
  std::lock_guard<std::mutex> lock(g_mu);
  try {
    if (!fb || fb_len == 0) {
      throw std::runtime_error("empty model buffer");
    }
    auto flat = inflate_fbz(fb, fb_len);
    auto model = akida::Model::from_buffer(reinterpret_cast<const char*>(flat.data()),
                                           flat.size());
    auto dev = hardware_device();
    map_all_nps(*model, dev);
    bool hardware = false;
    for (const auto& seq : model->sequences()) {
      if (seq->backend() == akida::BackendType::Hardware) {
        hardware = true;
      } else {
        throw std::runtime_error("mapped sequence is not Hardware");
      }
    }
    if (!hardware) {
      throw std::runtime_error("map produced no Hardware sequence");
    }
    g_in_elems = akida::shape_size(model->input_shape());
    g_out_elems = akida::shape_size(model->output_shape());
    if (g_in_elems == 0 || g_out_elems == 0) {
      throw std::runtime_error("mapped model has empty input or output shape");
    }
    g_model = std::move(model);
    if (in_elems) {
      *in_elems = g_in_elems;
    }
    if (out_elems) {
      *out_elems = g_out_elems;
    }
    return 0;
  } catch (const std::exception& e) {
    g_model.reset();
    g_in_elems = 0;
    g_out_elems = 0;
    g_inference_clk = 0;
    set_err(err, err_len, e.what());
    return -1;
  }
}

extern "C" int akida_k_infer(const uint8_t* input, size_t input_len, float* output,
                             size_t output_len, size_t* written, char* err,
                             size_t err_len) {
  std::lock_guard<std::mutex> lock(g_mu);
  try {
    if (!g_model) {
      throw std::runtime_error("no model mapped");
    }
    if (!input || !output) {
      throw std::runtime_error("null infer buffer");
    }
    if (g_in_elems == 0 || input_len == 0 || input_len % g_in_elems != 0) {
      throw std::runtime_error("input length is not a whole number of frames");
    }
    const uint32_t batch = static_cast<uint32_t>(input_len / g_in_elems);
    const size_t need = static_cast<size_t>(batch) * g_out_elems;
    if (output_len < need) {
      throw std::runtime_error("output buffer shorter than class vector");
    }

    auto in_shape = g_model->input_shape();
    std::vector<uint32_t> dims;
    dims.push_back(batch);
    for (size_t i = 0; i < in_shape.size(); ++i) {
      dims.push_back(in_shape[i]);
    }
    akida::Shape batch_shape(dims);
    akida::DenseConstPtr dense = akida::Dense::create_view(
        reinterpret_cast<const char*>(input), akida::TensorType::uint8, batch_shape,
        akida::Dense::Layout::RowMajor);
    auto dev = hardware_device();
    auto* hw = dev->hardware();
    if (!hw) {
      throw std::runtime_error("kernel device has no hardware clock");
    }
    hw->toggle_clock_counter(false);
    hw->toggle_clock_counter(true);
    const uint32_t before = hw->read_clock_counter();
    auto out = g_model->predict(dense, batch);
    const uint32_t after = hw->read_clock_counter();
    hw->toggle_clock_counter(false);
    g_inference_clk = after - before;
    if (out->size() != need) {
      throw std::runtime_error("predict size " + std::to_string(out->size()) +
                               " != class vector " + std::to_string(need));
    }
    if (out->type() == akida::TensorType::float32) {
      const float* p = out->data<float>();
      std::memcpy(output, p, need * sizeof(float));
    } else if (out->type() == akida::TensorType::int32) {
      const int32_t* p = out->data<int32_t>();
      for (size_t i = 0; i < need; ++i) {
        output[i] = static_cast<float>(p[i]);
      }
    } else if (out->type() == akida::TensorType::int8) {
      const int8_t* p = out->data<int8_t>();
      for (size_t i = 0; i < need; ++i) {
        output[i] = static_cast<float>(p[i]);
      }
    } else if (out->type() == akida::TensorType::uint8) {
      const uint8_t* p = out->data<uint8_t>();
      for (size_t i = 0; i < need; ++i) {
        output[i] = static_cast<float>(p[i]);
      }
    } else {
      throw std::runtime_error("unsupported predict tensor type");
    }
    if (written) {
      *written = need;
    }
    return 0;
  } catch (const std::exception& e) {
    set_err(err, err_len, e.what());
    return -1;
  }
}

extern "C" uint32_t akida_k_inference_clk(void) {
  std::lock_guard<std::mutex> lock(g_mu);
  return g_inference_clk;
}

extern "C" void akida_k_unload(void) {
  std::lock_guard<std::mutex> lock(g_mu);
  g_model.reset();
  g_in_elems = 0;
  g_out_elems = 0;
  g_inference_clk = 0;
}
