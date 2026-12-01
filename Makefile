ifndef RISCV
$(error RISCV is unset)
else
$(info Running with RISCV=$(RISCV))
endif

PREFIX ?= $RISCV/

SRCS = $(wildcard spike/*.cc config/*.cc perf/*.cc perf/*/*.cc)
HDRS = $(wildcard *.h spike/*.h config/*.h perf/*.h perf/*/*.h)
CXXFLAGS = -std=c++17 -O3 -fPIC -shared -I $(RISCV)/include -I . -I config -I spike -I perf \
           -DGEMMINI_CONFIG_DIR=\"$(CURDIR)/configs\"
LDFLAGS = -L $(RISCV)/lib -Wl,-rpath,$(RISCV)/lib

# MX Gemmini: gemmini (DIM 16), gemmini_dim<N>; plain BF16 Gemmini: gemmini_bf16_dim<N>
LIBS = libgemmini.so libgemmini_dim8.so libgemmini_dim32.so \
       libgemmini_bf16_dim8.so libgemmini_bf16_dim16.so libgemmini_bf16_dim32.so

default: $(LIBS)

libgemmini.so: $(SRCS) $(HDRS)
	g++ $(CXXFLAGS) $(LDFLAGS) -o $@ $(SRCS)

libgemmini_dim%.so: $(SRCS) $(HDRS)
	g++ $(CXXFLAGS) -DGEMMINI_DIM=$* $(LDFLAGS) -o $@ $(SRCS)

libgemmini_bf16_dim%.so: $(SRCS) $(HDRS)
	g++ $(CXXFLAGS) -DGEMMINI_BF16 -DGEMMINI_DIM=$* $(LDFLAGS) -o $@ $(SRCS)

.PHONY: install clean
install: $(LIBS)
	cp $(LIBS) $(RISCV)/lib

clean:
	rm -f *.so
