#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "perf_config.h"
#include "gemmini_config.h"

namespace gperf {

void config_t::finalize() {
  const double d = mesh_dim, row = spad_row_bytes();
  auto fill = [this](double &p, const char *name, double v) {
    if (p == 0) { p = v; derived.push_back(name); }
  };
  fill(loop_max_block_len, "loop.max_block_len", std::max(1.0, std::floor(dma_get_bytes / row)));
  fill(spad_bank_rows, "spad.bank_rows", spad_capacity_kib * 1024 / (spad_banks * row));
  fill(acc_total_rows, "acc.total_rows", acc_capacity_kib * 1024 * 8 / (64 * d));
  fill(acc_bank_rows, "acc.bank_rows", acc_total_rows / acc_banks);
  fill(mesh_fill_latency, "mesh.fill_latency", 2 * d + 1);
  fill(mesh_commit_latency, "mesh.commit_latency", 3 * d + 3);
  fill(dma_spad_write_bytes_per_cycle, "dma.spad_write_bytes_per_cycle", row);
  fill(st_elems_per_acc_read, "st.elems_per_acc_read", 2 * std::max(d, 16.0));
  fill(sreq_cycles_per_block, "sreq.cycles_per_block", std::max(1.0, 64 / row));
}

bool config_t::set(const std::string &name, double v) {
#define GPERF_SET(sec, n, def, doc) if (name == #sec "." #n) { sec##_##n = v; return true; }
  GPERF_PARAMS(GPERF_SET)
#undef GPERF_SET
  return false;
}

void config_t::dump(FILE *f) const {
  fprintf(f, "gemmini perf config (%s, DIM %g; * = changed from the default, a = derived from DIM):\n",
          name.c_str(), mesh_dim);
  auto mark = [this](const char *name, double v, double def) {
    for (const std::string &s : derived) if (s == name) return " a";
    return v != def ? " *" : "  ";
  };
#define GPERF_DUMP(sec, n, def, doc) \
  fprintf(f, "  %-32s %10g%s   %s\n", #sec "." #n, sec##_##n, mark(#sec "." #n, sec##_##n, (double)(def)), doc);
  GPERF_PARAMS(GPERF_DUMP)
#undef GPERF_DUMP
}

config_t config_t::from_env() {
  config_t c;
  const gemmini_config_t &f = gemmini_config_t::get();
  c.name = f.where();
  c.mesh_dim = f.dim;
  if (!f.vpu) { c.vpu_units = 0; c.rs_ld_entries = 8; }   // ConfigsMx.scala vpu()
  if (c.mesh_dim != 16) c.acc_banks = 1;                   // ConfigsMx.scala mesh()
  if (f.spad_kib) c.spad_capacity_kib = f.spad_kib;
  if (f.spad_banks) c.spad_banks = f.spad_banks;
  if (f.acc_kib) c.acc_capacity_kib = f.acc_kib;
  if (f.acc_banks) c.acc_banks = f.acc_banks;
  for (const auto &[k, v] : f.perf)
    if (!c.set(k, v)) { fprintf(stderr, "gemmini perf: %s: unknown parameter '%s'\n", f.where().c_str(), k.c_str()); abort(); }

  if (const char *s = getenv("GEMMINI_PERF_SET")) {
    std::string all(s);
    size_t pos = 0;
    while (pos < all.size()) {
      size_t end = all.find(',', pos);
      if (end == std::string::npos) end = all.size();
      std::string kv = all.substr(pos, end - pos);
      size_t eq = kv.find('=');
      if (eq == std::string::npos || !c.set(kv.substr(0, eq), atof(kv.c_str() + eq + 1))) {
        fprintf(stderr, "gemmini perf: bad GEMMINI_PERF_SET entry '%s' (want section.name=value)\n", kv.c_str());
        abort();
      }
      pos = end + 1;
    }
  }
  c.finalize();
  if (getenv("GEMMINI_PERF_DUMP_CONFIG")) c.dump(stderr);
  return c;
}

}  // namespace gperf
