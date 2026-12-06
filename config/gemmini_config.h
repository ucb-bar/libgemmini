#ifndef GEMMINI_CONFIG_H
#define GEMMINI_CONFIG_H

#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

// Hardware parameters from GEMMINI_PARAMS=<path>.yaml; without a file, every format and feature is on
enum mx_format_bit : unsigned { F_FP4 = 1, F_E3M2 = 2, F_E2M3 = 4, F_E4M3 = 8, F_E5M2 = 16 };
static const char *const mx_format_names[] = {"fp4", "e3m2", "e2m3", "e4m3", "e5m2"};

struct gemmini_config_t {
  std::string path;                                    // the YAML file, empty for the defaults
  int dim = 16;
  // memories (0: the model's defaults); rows follow from DIM as in the Chisel config; lut_codebooks: for software
  int spad_kib = 0, spad_banks = 0, acc_kib = 0, acc_banks = 0, lut_codebooks = 0;
  bool bf16 = false;                                   // type: bf16 (non-MX BF16 baseline) or mx
  unsigned formats[2] = {31, 31};                      // MX formats of the activation / weight operand
  unsigned dual[2] = {31, 31};                         // formats that can run 2 per lane via the LUT, act / weight
  bool lut = true, vpu = true, asym = true;            // asym: PE modes for differing act / weight widths
  std::vector<std::array<int, 4>> precision;           // per mesh row {prod exp, frac, acc exp, frac}; empty: default
  std::vector<std::pair<std::string, double>> perf;    // perf_config.h parameters

  std::string where() const { return path.empty() ? "the default parameters" : path; }

  static const gemmini_config_t &get() {
    static const gemmini_config_t c = from_env();
    return c;
  }

 private:
  static std::string trim(const std::string &s) {
    const size_t b = s.find_first_not_of(" \t\r"), e = s.find_last_not_of(" \t\r");
    return b == std::string::npos ? "" : s.substr(b, e - b + 1);
  }
  static std::vector<std::string> split(const std::string &s, char sep) {
    std::vector<std::string> v;
    for (size_t p = 0; p <= s.size();) {
      size_t q = s.find(sep, p);
      if (q == std::string::npos) q = s.size();
      if (!trim(s.substr(p, q - p)).empty()) v.push_back(trim(s.substr(p, q - p)));
      p = q + 1;
    }
    return v;
  }

  static bool format_key(const std::string &k) {
    for (const char *p : {"", "act_", "wgt_"})
      if (k == std::string(p) + "formats" || k == std::string(p) + "dual_throughput") return true;
    return false;
  }

  static gemmini_config_t from_env() {
    gemmini_config_t c;
    const char *e = getenv("GEMMINI_PARAMS");
    if (!e || !*e) return c;
    const std::string path(e);
    std::ifstream in(path);
    int ln = 0;
    auto fail = [&](const std::string &m) {
      fprintf(stderr, "gemmini: GEMMINI_PARAMS %s:%d: %s\n", path.c_str(), ln, m.c_str());
      exit(1);
    };
    if (!in) fail("cannot open");
    c.path = path;

    std::string line, sec;
    bool both_set[2] = {}, side_set[2] = {};   // [formats, dual_throughput]
    while (std::getline(in, line)) {
      ln++;
      const bool indented = !line.empty() && (line[0] == ' ' || line[0] == '\t');
      const std::string s = trim(line.substr(0, line.find('#')));
      if (s.empty()) continue;
      const size_t colon = s.find(':');
      if (!indented) {
        if (colon == std::string::npos) fail("expected 'key: value'");
        sec = trim(s.substr(0, colon));
        const std::string val = trim(s.substr(colon + 1));
        if (sec == "dim") c.dim = atoi(val.c_str());
        else if (int *m = sec == "spad_kib" ? &c.spad_kib : sec == "spad_banks" ? &c.spad_banks : sec == "acc_kib" ?
                 &c.acc_kib : sec == "acc_banks" ? &c.acc_banks : sec == "lut_codebooks" ? &c.lut_codebooks : nullptr) {
          *m = atoi(val.c_str());
          if (*m <= 0) fail(sec + ": a positive integer");
        }
        else if (sec == "type") {
          if (val != "mx" && val != "bf16") fail("type: mx or bf16");
          c.bf16 = val == "bf16";
        }
        else if (sec == "features") {
          if (val.size() < 2 || val.front() != '[' || val.back() != ']') fail(sec + ": expected [a, b, ...]");
          c.lut = c.vpu = c.asym = false;
          for (const std::string &t : split(val.substr(1, val.size() - 2), ',')) {
            bool *b = t == "lut" ? &c.lut : t == "vpu" ? &c.vpu : t == "asym" ? &c.asym : nullptr;
            if (!b) fail("unknown feature '" + t + "' (lut vpu asym)");
            *b = true;
          }
        } else if (format_key(sec)) {
          if (val.size() < 2 || val.front() != '[' || val.back() != ']') fail(sec + ": expected [a, b, ...]");
          const bool dual = sec.find("dual_throughput") != std::string::npos;
          const int side = sec.compare(0, 4, "act_") == 0 ? 0 : sec.compare(0, 4, "wgt_") == 0 ? 1 : -1;
          (side < 0 ? both_set : side_set)[dual] = true;
          const std::string base = dual ? "dual_throughput" : "formats";
          if (both_set[dual] && side_set[dual]) fail("use " + base + " or act_" + base + " / wgt_" + base + ", not both");
          unsigned *dst = dual ? c.dual : c.formats;
          if (side != 1) dst[0] = 0;
          if (side != 0) dst[1] = 0;
          for (const std::string &t : split(val.substr(1, val.size() - 2), ',')) {
            int i = 0;
            while (i < 5 && t != mx_format_names[i]) i++;
            if (i == 5) fail("unknown format '" + t + "' (fp4 e3m2 e2m3 e4m3 e5m2)");
            if (dual && i == 0) fail("fp4 always runs 2 per lane; leave it out of " + sec);
            if (side != 1) dst[0] |= 1u << i;
            if (side != 0) dst[1] |= 1u << i;
          }
        } else if (sec != "mesh_precision" && sec != "perf") fail("unknown key '" + sec + "'");
      } else if (sec == "mesh_precision") {
        // - {rows: 0-7, prod: e4m3, acc: e4m4}
        if (s.size() < 4 || s[0] != '-' || s.find('{') == std::string::npos || s.back() != '}')
          fail("expected '- {rows: a-b, prod: eXmY, acc: eXmY}'");
        int lo = -1, hi = -1, p[2] = {-1, -1}, a[2] = {-1, -1};
        const size_t ob = s.find('{');
        for (const std::string &kv : split(s.substr(ob + 1, s.size() - ob - 2), ',')) {
          const size_t k = kv.find(':');
          const std::string key = trim(kv.substr(0, k)), val = k == std::string::npos ? "" : trim(kv.substr(k + 1));
          if (key == "rows") { if (sscanf(val.c_str(), "%d-%d", &lo, &hi) == 1) hi = lo; }
          else if (key == "prod" || key == "acc") {
            int *t = key == "prod" ? p : a;
            if (sscanf(val.c_str(), "e%dm%d", &t[0], &t[1]) != 2) fail(key + ": expected eXmY");
          } else fail("unknown field '" + key + "'");
        }
        if (lo < 0 || hi < lo || p[0] < 0 || a[0] < 0) fail("needs rows, prod and acc");
        if ((int)c.precision.size() <= hi) c.precision.resize(hi + 1, {-1, -1, -1, -1});
        for (int r = lo; r <= hi; r++) c.precision[r] = {p[0], p[1], a[0], a[1]};
      } else if (sec == "perf") {
        if (colon == std::string::npos) fail("expected 'section.name: value'");
        c.perf.emplace_back(trim(s.substr(0, colon)), atof(s.substr(colon + 1).c_str()));
      } else fail("unexpected indented line");
    }
    const bool dual_set = both_set[1] || side_set[1];
    if (!c.lut && !dual_set) c.dual[0] = c.dual[1] = 0;   // no LUT: nothing runs 2 per lane through it
    if (!c.lut && (c.dual[0] | c.dual[1])) { ln = 0; fail("dual_throughput needs the lut feature"); }
    if (c.dim < 8 || c.dim > 64 || (c.dim & (c.dim - 1))) { ln = 0; fail("dim: a power of 2 from 8 to 64"); }
    for (size_t r = 0; r < c.precision.size(); r++)
      if (c.precision[r][0] < 0) { ln = 0; fail("mesh_precision: row " + std::to_string(r) + " missing"); }
    if (!c.precision.empty() && (int)c.precision.size() != c.dim) {
      ln = 0; fail("mesh_precision covers " + std::to_string(c.precision.size()) + " rows, dim is " + std::to_string(c.dim));
    }
    return c;
  }
};

#endif
