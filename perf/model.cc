#include "model.h"
#include "isa.h"

#include <cstdlib>

namespace gperf {

namespace {
bool is_loop_cmd(unsigned f) {
  return (f >= loop_ws_funct && f <= loop_ws_config_strides_DC_funct) || f == loop_ws_config_spad_AB_funct ||
         f == loop_ws_config_spad_C_funct || f == loop_ws_config_scales_funct || f == loop_ws_config_scale_strides_funct;
}
double out_fmt_bytes(unsigned fmt) { return fmt == 3 ? 2.0 : fmt == 0 ? 1.0 : 0.5; }   // BF16 / FP8 / 4-bit codes
const char *kQueueName[Q_COUNT] = {"ld", "ex", "st", "vec"};
}  // namespace

model_t::model_t(const config_t &c)
    : cfg_(c), mem_(c, eq_), spad_(c, eq_), acc_(c, eq_), reader_(c, eq_, mem_, spad_), writer_(c, eq_, mem_),
      rs_(c, eq_), load_(c, eq_, reader_, spad_, rs_), exec_(c, eq_, spad_, acc_, rs_),
      store_(c, eq_, spad_, acc_, writer_, rs_), scales_(c, eq_, mem_), luts_(c, eq_, mem_),
      vpu_(c, eq_, spad_, rs_), sreq_(c, eq_, spad_, rs_), loops_(c), front_(c), host_(c),
      dim_((uint32_t)c.mesh_dim) {
  // anything that frees a resource the command stream may be waiting on wakes it
  rs_.on_room([this] { kick_at(eq_.now()); });
  rs_.on_done([this](int tag) { loops_.completed(tag); kick_at(eq_.now()); });
  scales_.on_room([this] { kick_at(eq_.now()); });
  if (c.rs_vec_pending_gate) rs_.on_vec_pending([this] { return store_.pending_banks(); });
  store_.on_acc_hold([this] { return rs_.fp4_sr_waiting() || sreq_.fp4_active(); });
  sreq_.on_done([this] { store_.process(); });
  if (c.mem_host_tracking >= 2 && c.host_icache && c.host_core_model) core_.reset(new host_core_t(c));
  if (const char *p = getenv("GEMMINI_PERF_TRACE")) {
    trace_ = fopen(p, "w");
    trace_file() = trace_;
    if (trace_) {
      // the row ranges (a..d: lo-hi, w = written; acc rows have bit 40 set) let commands be matched to the RTL's by address
      fprintf(trace_, "what,queue,alloc,issue,done,spans\n");
      rs_.on_trace([this](const rs_cmd_t &c, cycle_t a, cycle_t i, cycle_t d) {
        char sp[160] = "", *o = sp;
        for (const span_t *s : {&c.a, &c.b, &c.c, &c.d})
          if (s->valid) o += snprintf(o, sizeof(sp) - (o - sp), "%llx-%llx%s ", (unsigned long long)s->lo,
                                      (unsigned long long)s->hi, s->write ? "w" : "");
        fprintf(trace_, "%s,%s,%lld,%lld,%lld,%s\n", c.what, kQueueName[c.q], (long long)a, (long long)i, (long long)d, sp);
      });
    }
  }
}

model_t::~model_t() {
  if (trace_) {
    trace_file() = nullptr;
    fclose(trace_);
  }
}

void model_t::kick_at(cycle_t t) {
  if (t < eq_.now()) t = eq_.now();
  if (step_ev_ && step_at_ <= t) return;
  eq_.cancel(step_ev_);
  step_at_ = t;
  step_ev_ = eq_.at(t, [this] {
    step_ev_ = 0;
    step_at_ = NEVER;
    step();
  });
}

uint64_t model_t::rs_alloc(rs_cmd_t c) { return rs_.alloc(std::move(c)); }

// A preload's C range in the RS: DIM rows from its address (packed MX acc: from the start of its DIM-row group).
span_t model_t::preload_c_span(local_addr_t c) const {
  if (!c.garbage() && c.is_acc())
    c = local_addr_t{c.raw & ~(uint32_t)(dim_ - 1)};
  return make_span(c, dim_, true);
}

// The scratchpad banks a range touches (accumulator ranges: none).
uint32_t model_t::bank_mask(const span_t &s) const {
  if (!s.valid || (s.lo >> 40)) return 0;
  uint32_t m = 0;
  for (uint64_t r = s.lo; r < s.hi; r += cfg_.spad_bank_rows) m |= 1u << spad_.bank_of((uint32_t)r);
  return m | (1u << spad_.bank_of((uint32_t)(s.hi - 1)));
}

void model_t::step() {
  const cycle_t now = eq_.now();
  bool progress = false;
  // input side: LoopMatmul takes a loop config / LOOP_WS from the front end when its slot is free
  if (front_.head_ready(now) && is_loop_cmd(front_.head().funct) && loops_.config_slot_free()) {
    const rocc_cmd_t c = front_.head();
    front_.pop();
    taken_++;
    last_taken_ = now;
    if (c.funct == loop_ws_funct) loops_.run(c.rs1, c.rs2, now, out_bytes_, cfg_reads_act0_, mx_multi_, mx_multi_act_);
    else loops_.config(c.funct, c.rs1, c.rs2);
    progress = true;
  }
  // output side: one command per cycle; a raw command that may bypass the configured loops wins it
  if (last_out_ < now && !loops_.idle() && front_.head_ready(now) && !is_loop_cmd(front_.head().funct) &&
      may_pass(front_.head()) && (passing_ = true, issue_raw(front_.head()))) {
    passing_ = false;
    if (front_.head().funct == mxquant_config_mvout_funct) loops_.note_passed_ex();
    loops_.invalidate_scale_reuse();
    front_.pop();
    taken_++;
    last_taken_ = now;
    last_out_ = now;
    kick_at(now + 1);
    return;
  }
  passing_ = false;
  if (last_out_ < now) {
    loop_cmd_t lc;
    cycle_t wake = NEVER;
    if (loops_.next(now, &lc, &wake)) {
      if (issue_loop(lc)) { progress = true; }
    } else if (loops_.idle() && front_.head_ready(now) && !is_loop_cmd(front_.head().funct)) {
      if (issue_raw(front_.head())) {
        loops_.invalidate_scale_reuse();
        front_.pop();
    taken_++;
    last_taken_ = now;
        last_out_ = now;
        progress = true;
      }
    }
    if (wake != NEVER) kick_at(wake);
  } else {
    kick_at(last_out_ + 1);
  }
  if (progress) kick_at(now + 1);
  else if (!front_.empty() && front_.head_arrival() > now) kick_at(front_.head_arrival());
}

// vec_bypass (LoopMatmul.scala): raw VPU/BF16 requant missing loop rows, scale config/load once only stores remain, spad mvin/config_ld once loop loads issued.
bool model_t::may_pass(const rocc_cmd_t &c) const {
  if (cfg_.vpu_units <= 0) return false;
  const unsigned f = c.funct;
  if (f == vpu_exec_funct) {
    if (!rs_.has_room(Q_VEC)) return false;
    const vpu_t::cmd_t v = vpu_t::decode(c.rs1, c.rs2, ra_field_bits(cfg_));
    span_t s[4] = {make_span(local_addr_t{v.src1}, v.rows, false), make_span(local_addr_t{v.dst}, vpu_t::dst_rows(v), true),
                   vpu_t::uses_src2(v.op) ? make_span(local_addr_t{v.src2}, vpu_t::src2_rows(v), false) : span_t{},
                   v.op == 13 ? make_span(local_addr_t{v.dst2}, vpu_t::groups(v), true) : span_t{}};
    for (const auto &x : s) if (loops_.rows_hit(x)) return false;
    return true;
  }
  if (f == spad_requant_funct) {
    if (!rs_.has_room(Q_VEC) || out_bytes_ != 2.0) return false;
    const spad_requant_t::cmd_t s = spad_requant_t::decode(c.rs1, c.rs2, ra_field_bits(cfg_));
    if (loops_.rows_hit(sreq_.read_span(s)) || loops_.rows_hit(sreq_.write_span(s))) return false;
    return !(s.resident && loops_.resident_sr_blocked());
  }
  if (f == mxquant_config_mvout_funct || (f == mx_load_scales_funct && ((c.rs2 >> 54) & 1))) {
    if (!loops_.only_stores_left() || out_bytes_ != 2.0) return false;
    return f != mxquant_config_mvout_funct || (loops_.ex_has_room() && rs_.has_room(Q_EX));
  }
  if ((f == config_funct && (c.rs1 & 3) == 1) || f == mvin_funct) {
    if (!loops_.loads_done() || !rs_.has_room(Q_LD)) return false;
    if (f == config_funct) return true;
    const local_addr_t dst{(uint32_t)c.rs2};
    if (dst.is_acc() || dst.garbage()) return false;
    const load_unit_t::mvin_t m{dst, c.rs1, (uint32_t)((c.rs2 >> 48) & 0xFFFF), (uint32_t)((c.rs2 >> 32) & 0xFFFF), 0, 0};
    return !loops_.rows_hit(load_.dst_span(m));
  }
  return false;
}

bool model_t::issue_loop(const loop_cmd_t &c) {
  const cycle_t now = eq_.now();
  switch (c.kind) {
    case L_EX: {
      if (!rs_.has_room(Q_EX)) return false;
      rs_cmd_t pre;
      pre.q = Q_EX;
      pre.a = make_span(c.b, dim_, false);
      // the RS sees DIM C rows even though a single-throughput tile uses DIM/4, so it overlaps the next tiles
      pre.b = preload_c_span(c.c);
      pre.tag = LC_EX;
      pre.what = "loop_preload";
      pre.unit_has_room = [this] { return exec_.has_room(); };
      pre.start = [this, c](uint64_t id) {
        execute_unit_t::ex_cmd_t e;
        e.kind = execute_unit_t::ex_cmd_t::PRELOAD;
        e.b = c.b;
        e.c = c.c;
        exec_.accept(id, e);
      };
      rs_alloc(std::move(pre));
      loops_.emitted(c);
      // the compute leaves the next cycle (two commands from the Ex unroller)
      last_out_ = now + 1;
      const loop_cmd_t cc = c;
      eq_.at(now + 1, [this, cc] {
        rs_cmd_t comp;
        comp.q = Q_EX;
        comp.a = make_span(cc.a, cc.rows, false);
        comp.tag = LC_EX;
        comp.what = "loop_compute";
        comp.unit_has_room = [this] { return exec_.has_room(); };
        comp.start = [this, cc](uint64_t id) {
          execute_unit_t::ex_cmd_t e;
          e.kind = execute_unit_t::ex_cmd_t::COMPUTE;
          e.a = cc.a;
          e.rows = cc.rows;
          exec_.accept(id, e);
        };
        rs_alloc(std::move(comp));   // the ex queue may be full for an instant; RTL would stall a cycle
      });
      return true;
    }
    case L_LDS: {   // to the scale loader, not the RS
      if (!scales_.has_room()) return false;
      scales_.submit({c.dram, c.len, c.rows, c.stride ? c.stride : c.len, c.sel, c.half, true});
      break;
    }
    case L_SCFG: {   // managed CONFIG_SCALE_MEM: waits for its halves, then claims them
      if (!rs_.has_room(Q_EX)) return false;
      rs_cmd_t r;
      r.q = Q_EX;
      r.config = true;
      r.tag = LC_EX;
      r.what = "loop_scale_cfg";
      r.scale_cfg_act0 = c.half == 0;
      r.unit_has_room = [this] { return exec_.has_room(); };
      const int h = c.half;
      const bool reuse = c.a_reuse;
      r.start = [this, h, reuse](uint64_t id) {
        execute_unit_t::ex_cmd_t e;
        e.kind = execute_unit_t::ex_cmd_t::CONFIG;
        e.wait_for = [this, h, reuse](done_t cb) {
          scales_.when([this, h, reuse] { return (reuse || scales_.ready(0 * 2 + h)) && scales_.ready(1 * 2 + h); }, cb);
        };
        e.on_execute = [this, h] { scales_.config(h, h, true); };
        exec_.accept(id, e);
      };
      rs_alloc(std::move(r));
      break;
    }
    case L_LDA:
    case L_LDB: {
      if (!rs_.has_room(Q_LD)) return false;
      const load_unit_t::mvin_t m{c.local, c.dram, c.rows, c.cols, 0, c.stride};
      rs_cmd_t r;
      r.q = Q_LD;
      r.a = load_.dst_span(m);
      r.tag = LC_LD;
      r.what = c.kind == L_LDA ? "loop_lda" : "loop_ldb";
      r.unit_has_room = [this] { return load_.has_room(); };
      r.start = [this, m](uint64_t id) { load_.accept(id, m); };
      rs_alloc(std::move(r));
      break;
    }
    case L_STC:
    case L_STSPAD: {
      if (!rs_.has_room(Q_ST)) return false;
      store_unit_t::st_cmd_t s;
      s.kind = c.kind == L_STC ? store_unit_t::st_cmd_t::TO_DRAM : store_unit_t::st_cmd_t::TO_SPAD;
      s.src = c.local;
      s.rows = c.rows;
      s.cols = c.cols;
      s.dram = c.dram;
      s.stride = c.stride;
      s.dst = c.dst;
      s.out_bytes = c.out_bytes;
      s.out_mult = c.out_mult;
      rs_cmd_t r;
      r.q = Q_ST;
      r.a = c.rs_span;   // L_STC and L_STSPAD both carry the RTL's range
      r.b = c.out_span;
      r.sr_ordered_store = c.kind == L_STC || c.out_bytes < 2.0;   // a BF16 StCSpad store sets rs2[63]
      r.tag = LC_ST;
      r.what = c.kind == L_STC ? "loop_stc" : "loop_stspad";
      r.unit_has_room = [this] { return store_.has_room(); };
      r.start = [this, s](uint64_t id) { store_.accept(id, s); };
      rs_alloc(std::move(r));
      break;
    }
    default: return false;
  }
  loops_.emitted(c);
  last_out_ = now;
  return true;
}

bool model_t::issue_raw(const rocc_cmd_t &cmd) {
  const unsigned f = cmd.funct;
  const uint64_t rs1 = cmd.rs1, rs2 = cmd.rs2;
  if (luts_.busy()) return false;   // MX_LOAD_LUT blocks the stream while it runs
  auto rs_cmd = [&](queue_t q, span_t a, span_t b, bool config, const char *what, std::function<bool()> room,
                    std::function<void(uint64_t)> start) {
    if (!rs_.has_room(q)) return false;
    rs_cmd_t r;
    // a CONFIG_SCALE_MEM that bypassed the loops counts in their ex utilization until it completes
    if (passing_ && f == mxquant_config_mvout_funct) r.tag = LC_EX;
    if (f == mvout_funct) r.sr_ordered_store = true;   // raw mvout
    if (f == mxquant_config_mvout_funct) r.scale_cfg_act0 = !(((rs2 >> 17) & 1) && ((rs1 >> 60) & 1) && !((rs1 >> 63) & 1));
    r.q = q;
    r.a = a;
    r.b = b;
    r.config = config;
    r.what = what;
    r.unit_has_room = std::move(room);
    r.start = std::move(start);
    rs_alloc(std::move(r));
    return true;
  };
  const span_t none;
  switch (f) {
    case config_funct: {
      const unsigned type = rs1 & 3;
      if (type == 0) {
        if (!rs_.has_room(Q_EX)) return false;
        if (!((rs1 >> 7) & 1)) {
          out_bytes_ = out_fmt_bytes((rs1 >> 14) & 3);
          // mx_multi_elem(_act): an FP6/FP4 (format != 0) or E5M2 (altfmt) weight / activation is quad
          const uint32_t wfmt = (rs1 >> 12) & 3, afmt = (rs1 >> 10) & 3, alt = (rs1 >> 6) & 1;
          const uint32_t walt = alt ^ ((rs1 >> 31) & 1);
          mx_multi_ = wfmt != 0 || walt;
          mx_multi_act_ = afmt != 0 || alt;
        }
        return rs_cmd(Q_EX, none, none, true, "config_ex", [this] { return exec_.has_room(); }, [this](uint64_t id) {
          execute_unit_t::ex_cmd_t e;
          e.kind = execute_unit_t::ex_cmd_t::CONFIG;
          exec_.accept(id, e);
        });
      }
      if (type == 1)
        return rs_cmd(Q_LD, none, none, true, "config_ld", nullptr, [this, rs1, rs2](uint64_t) { load_.config(rs1, rs2); });
      return rs_cmd(Q_ST, none, none, true, "config_st", nullptr, [this, rs1, rs2](uint64_t) { store_.config(rs1, rs2); });
    }
    case mvin2_funct: case mvin_funct: case mvin3_funct: {
      const int state = f == mvin_funct ? 0 : f == mvin2_funct ? 1 : 2;
      const load_unit_t::mvin_t m{local_addr_t{(uint32_t)rs2}, rs1, (uint32_t)((rs2 >> 48) & 0xFFFF),
                                  (uint32_t)((rs2 >> 32) & 0xFFFF), state, 0};
      return rs_cmd(Q_LD, load_.dst_span(m), none, false, "mvin", [this] { return load_.has_room(); },
                    [this, m](uint64_t id) { load_.accept(id, m); });
    }
    case mvout_funct: {
      store_unit_t::st_cmd_t s;
      s.kind = store_unit_t::st_cmd_t::TO_DRAM;
      s.src = local_addr_t{(uint32_t)rs2};
      s.rows = (rs2 >> 48) & 0xFFFF;
      s.cols = (rs2 >> 32) & 0xFFFF;
      s.dram = rs1;
      s.out_bytes = out_bytes_;
      return rs_cmd(Q_ST, store_.src_span(s), none, false, "mvout", [this] { return store_.has_room(); },
                    [this, s](uint64_t id) { store_.accept(id, s); });
    }
    case preload_funct: {   // raw: the ex unit pairs it with the next COMPUTE
      execute_unit_t::ex_cmd_t e;
      e.kind = execute_unit_t::ex_cmd_t::PRELOAD;
      e.b = local_addr_t{(uint32_t)rs1};
      e.c = local_addr_t{(uint32_t)rs2};
      return rs_cmd(Q_EX, make_span(e.b, dim_, false), preload_c_span(e.c), false, "preload",
                    [this] { return exec_.has_room(); }, [this, e](uint64_t id) { exec_.accept(id, e); });
    }
    case compute_preloaded_funct: case compute_accumulated_funct: {
      execute_unit_t::ex_cmd_t e;
      e.kind = execute_unit_t::ex_cmd_t::COMPUTE;
      e.a = local_addr_t{(uint32_t)rs1};
      e.rows = (rs1 >> 48) & 0xFFFF;
      return rs_cmd(Q_EX, make_span(e.a, e.rows ? e.rows : dim_, false), none, false, "compute",
                    [this] { return exec_.has_room(); }, [this, e](uint64_t id) { exec_.accept(id, e); });
    }
    case mxquant_config_mvout_funct: {  // CONFIG_SCALE_MEM: an ex-queue config that drains the mesh
      const int act = (rs1 >> 60) & 1, wgt = (rs1 >> 61) & 1;
      const bool wait = (rs2 >> 16) & 1, managed = (rs2 >> 17) & 1, reuse = (rs2 >> 18) & 1;
      cfg_reads_act0_ = !(managed && act == 1 && !((rs1 >> 63) & 1));
      return rs_cmd(Q_EX, none, none, true, "config_scale_mem", [this] { return exec_.has_room(); },
                    [this, act, wgt, wait, managed, reuse](uint64_t id) {
                      execute_unit_t::ex_cmd_t e;
                      e.kind = execute_unit_t::ex_cmd_t::CONFIG;
                      if (wait || managed)
                        e.wait_for = [this, act, wgt, wait, managed, reuse](done_t cb) {
                          scales_.when([this, act, wgt, wait, managed, reuse] {
                            const bool landed = !wait || (scales_.landed(act) && scales_.landed(2 + wgt));
                            const bool ready = !managed || ((reuse || scales_.ready(act)) && scales_.ready(2 + wgt));
                            return landed && ready;
                          }, cb);
                        };
                      e.on_execute = [this, act, wgt, managed] { scales_.config(act, wgt, managed); };
                      exec_.accept(id, e);
                    });
    }
    case mx_load_scales_funct: {  // to the scale loader, not the RS
      if (!scales_.has_room()) return false;
      const uint64_t addr = rs1 & 0xFFFFFFFFFFULL, pitch = (rs1 >> 40) & 0xFFFFFF;
      const uint32_t len = (uint32_t)(rs2 & 0xFFFFFFFFu);
      uint32_t rows = (uint32_t)((rs2 >> 46) & 0xFF);
      if (rows == 0) rows = 1;
      const int sel = (rs2 >> 32) & 1, half = (rs2 >> 45) & 1;   // dest[12] picks the half
      scales_.submit({addr, len, rows, pitch ? pitch : len, sel, half, (bool)((rs2 >> 54) & 1)});
      return true;
    }
    case mx_load_lut_funct:    // one at a time; the stream waits until it is done
      luts_.load(rs1, (uint32_t)(rs2 & 0xFFFFFFFFu), (uint32_t)((rs2 >> 34) & 0x3F),
                 [this](cycle_t t) { kick_at(t); });
      return true;
    case flush_funct: case clkgate_en_funct: case mx_lut_disable_funct: case counter_op_funct:   // retire in the Controller
      return true;
    case vpu_exec_funct: {  // src1 / src2 read, dst / dst2 written (exact footprints, ReservationStation.scala)
      if (!rs_.has_room(Q_VEC)) return false;
      const vpu_t::cmd_t v = vpu_t::decode(rs1, rs2, ra_field_bits(cfg_));
      rs_cmd_t r;
      r.q = Q_VEC;
      r.vec = 1;
      r.what = "vpu";
      r.a = make_span(local_addr_t{v.src1}, v.rows, false);
      r.b = make_span(local_addr_t{v.dst}, vpu_t::dst_rows(v), true);
      if (vpu_t::uses_src2(v.op)) r.c = make_span(local_addr_t{v.src2}, vpu_t::src2_rows(v), false);
      if (v.op == 13) r.d = make_span(local_addr_t{v.dst2}, vpu_t::groups(v), true);
      r.read_banks = bank_mask(r.a) | bank_mask(r.c);
      r.sp_banks = bank_mask(r.a) | bank_mask(r.b) | bank_mask(r.c) | bank_mask(r.d);
      r.unit_has_room = [this] { return vpu_.has_room(); };
      r.start = [this, v](uint64_t id) { vpu_.accept(id, v); };
      rs_alloc(std::move(r));
      return true;
    }
    case spad_requant_funct: {
      if (!rs_.has_room(Q_VEC)) return false;
      const spad_requant_t::cmd_t s = spad_requant_t::decode(rs1, rs2, ra_field_bits(cfg_));
      rs_cmd_t r;
      r.q = Q_VEC;
      r.vec = 2;
      r.what = "spad_requant";
      r.a = sreq_.read_span(s);
      r.b = sreq_.write_span(s);
      r.read_banks = bank_mask(r.a);
      r.sp_banks = bank_mask(r.a) | bank_mask(r.b);
      r.fp4_sr = s.fp4;
      // FP4 never shares the requantizer: it starts once no accumulator beat is in flight (sr_free_fp4)
      if (s.fp4) r.unit_has_room = [this] { return sreq_.has_room() && !store_.acc_reading(); };
      else r.unit_has_room = [this] { return sreq_.has_room(); };
      r.start = [this, s](uint64_t id) { sreq_.accept(id, s); };
      rs_alloc(std::move(r));
      return true;
    }
    default:
      unmodelled_["funct " + std::to_string(f)]++;
      return true;
  }
}

void model_t::command(unsigned f, uint64_t rs1, uint64_t rs2, uint64_t instret, bool xd) {
  cmds_++;
  const cycle_t offered = host_.now(instret);
  eq_.advance_to(offered);
  while (front_.full() && eq_.step()) {}   // the core stalls until the path has room
  const cycle_t t = cmax(offered, eq_.now());
  host_.wait_until(instret, t);
  eq_.advance_to(t);
  if (trace_) fprintf(trace_, "host_cmd%u,host,%lld,%lld,%lld\n", f, (long long)offered, (long long)t, (long long)t);
  kick_at(front_.push(f, rs1, rs2, t));
  if (xd) {   // the answer comes back once the command is taken (COUNTER_OP: by the Controller)
    const uint64_t mine = cmds_;
    while (taken_ < mine && eq_.step()) {}
    host_.wait_until(instret, last_taken_ + (cycle_t)cfg_.host_rocc_resp_cycles);
  }
}

cycle_t model_t::rdcycle(uint64_t instret) {
  const cycle_t t = host_.now(instret);
  trace_ev("rdcycle", t);
  return t;
}

void model_t::fence(uint64_t instret) {
  fences_++;
  eq_.advance_to(host_.now(instret));
  const cycle_t offered = host_.now(instret);
  eq_.run_all();   // the core waits for Gemmini to go idle (its busy signal, not the L2's background work)
  check_stuck("fence");
  host_.wait_until(instret, busy_until() + (cycle_t)cfg_.host_fence_cycles);
  if (trace_ && host_.now(instret) > offered)
    fprintf(trace_, "host_fence,host,%lld,%lld,%lld\n", (long long)offered, (long long)offered,
            (long long)host_.now(instret));
}

// When io.busy last dropped: RS entries, Put acks, scale/LUT loads, requant writes (not L2/DRAM background work).
cycle_t model_t::busy_until() const {
  cycle_t t = rs_.last_complete();
  t = cmax(t, mem_.last_ack());
  t = cmax(t, scales_.last_landed());
  t = cmax(t, luts_.last_done());
  t = cmax(t, store_.last_write());
  return t;
}

void model_t::finish() {
  eq_.run_all();
  check_stuck("end of program");
}

// With no events left anything still queued is a model deadlock (a modelling bug); report it once.
void model_t::check_stuck(const char *where) {
  if (front_.empty() && loops_.idle() && rs_.idle()) return;
  if (stuck_reported_) return;
  stuck_reported_ = true;
  fprintf(stderr, "gemmini perf: MODEL DEADLOCK at %s (cycle %lld): front end %s (head funct %d), loops %s, RS %s\n",
          where, (long long)eq_.now(), front_.empty() ? "empty" : "holds commands",
          front_.empty() ? -1 : (int)front_.head().funct, loops_.idle() ? "idle" : "busy", rs_.describe().c_str());
}

void model_t::report(FILE *f) const {
  fprintf(f, "gemmini perf [%s]: %llu commands, %llu loops, %llu fences; last activity %lld; host stalled %lld "
             "cycles; %llu events\n",
          cfg_.name.c_str(), (unsigned long long)cmds_, (unsigned long long)loops_.loops_run(),
          (unsigned long long)fences_, (long long)eq_.last_activity(), (long long)host_.stall_cycles(),
          (unsigned long long)eq_.events());
  fprintf(f, "  mesh: %llu tiles, %llu busy cycles; VPU: %llu commands\n", (unsigned long long)exec_.tiles(),
          (unsigned long long)exec_.busy_cycles(), (unsigned long long)vpu_.commands());
  fprintf(f, "  load: %llu bytes in %llu Gets (mean latency %.1f); store: %llu reads, %llu Puts; scales: %llu bytes\n",
          (unsigned long long)reader_.gets() ? (unsigned long long)reader_.bytes() : 0ULL,
          (unsigned long long)reader_.gets(), reader_.mean_latency(), (unsigned long long)store_.reads(), (unsigned long long)writer_.puts(),
          (unsigned long long)scales_.bytes());
  fprintf(f, "  memory: L2 %llu hits (%llu on a pending fill), %llu misses; bus busy %llu, DRAM busy %llu cycles; CPU stores %llu lines, "
             "L1 probes %llu, partial-write fills %llu, dirty write-backs %llu%s\n",
          (unsigned long long)mem_.hits(), (unsigned long long)mem_.pending_hits(), (unsigned long long)mem_.misses(), (unsigned long long)mem_.bus_busy(),
          (unsigned long long)mem_.dram_busy(), (unsigned long long)mem_.host_stores(),
          (unsigned long long)mem_.probes(), (unsigned long long)mem_.write_fills(),
          (unsigned long long)mem_.writebacks(), cfg_.mem_host_tracking ? "" : " (host tracking off)");
  if (cfg_.mem_host_tracking >= 2)
    fprintf(f, "  host: L1 misses %llu (dirty evictions %llu), %llu stall cycles on the CPU clock\n",
            (unsigned long long)mem_.host_l1_misses(), (unsigned long long)mem_.host_l1_writebacks(),
            (unsigned long long)mem_.host_stall());
  if (core_)
    fprintf(f, "  host pipeline: %.0f stall cycles (dependencies + branches); fp %llu, fdiv/fsqrt %llu, branches %llu\n",
            core_->stall(), (unsigned long long)(core_->count(host_core_t::K_FMA) + core_->count(host_core_t::K_FMISC)),
            (unsigned long long)(core_->count(host_core_t::K_FDIV) + core_->count(host_core_t::K_FSQRT)),
            (unsigned long long)(core_->count(host_core_t::K_BR) + core_->count(host_core_t::K_JAL) +
                                 core_->count(host_core_t::K_JALR)));
  fprintf(f, "  ports busy:");
  for (uint32_t b = 0; b < spad_.banks(); b++)
    fprintf(f, " sp%u r%llu/w%llu", b, (unsigned long long)spad_.read_bank(b).busy_cycles(),
            (unsigned long long)spad_.write_bank(b).busy_cycles());
  for (uint32_t b = 0; b < acc_.banks(); b++)
    fprintf(f, " acc%u %llu", b, (unsigned long long)acc_.bank(b).busy_cycles());
  fprintf(f, "\n");
  for (const auto &u : unmodelled_)
    fprintf(f, "  not modelled: %s x%llu\n", u.first.c_str(), (unsigned long long)u.second);
}

}  // namespace gperf
