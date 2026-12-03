ifndef RISCV
$(error RISCV is unset)
else
$(info Running with RISCV=$(RISCV))
endif

PREFIX ?= $RISCV/

SRCS = $(wildcard spike/*.cc config/*.cc perf/*.cc perf/*/*.cc)
HDRS = $(wildcard *.h spike/*.h config/*.h perf/*.h perf/*/*.h)
CXXFLAGS = -std=c++17 -O3 -fPIC -shared -I $(RISCV)/include -I . -I config -I spike -I perf
LDFLAGS = -L $(RISCV)/lib -Wl,-rpath,$(RISCV)/lib

# one model for every config: --extension=gemmini or mxgemmini (libmxgemmini.so links to libgemmini.so)
default: libgemmini.so libmxgemmini.so

libgemmini.so: $(SRCS) $(HDRS)
	g++ $(CXXFLAGS) $(LDFLAGS) -o $@ $(SRCS)

libmxgemmini.so: libgemmini.so
	ln -sf libgemmini.so $@

.PHONY: install clean
install: libgemmini.so
	cp libgemmini.so $(RISCV)/lib
	ln -sf libgemmini.so $(RISCV)/lib/libmxgemmini.so

clean:
	rm -f *.so
