# k31 engine: sm_121a (NVIDIA GB10) build rules for build/k31, build/libk31.so and build/tests/pex/pexd.
NVCC      ?= /usr/local/cuda/bin/nvcc
NCCL_HOME ?= /usr/local/lib/python3.12/dist-packages/nvidia/nccl
ARCH      := -arch=sm_121a
NVFLAGS   := -O3 $(ARCH) -std=c++17 -Xcompiler -fPIC -Xcompiler -Wall -Iinclude -Ihost -I$(NCCL_HOME)/include --expt-relaxed-constexpr -lineinfo
LDFLAGS   := -Xlinker -export-dynamic -L/usr/local/cuda/lib64 -lcudart -lcublas -L$(NCCL_HOME)/lib -l:libnccl.so.2 -Xlinker -rpath -Xlinker $(NCCL_HOME)/lib -libverbs
BUILD     := build

# KEXCL: optional kernel sources to exclude from KSRC
KEXCL ?=
KSRC := $(filter-out $(KEXCL),$(wildcard kernels/*/*.cu))
HSRC := $(wildcard host/*.cu) $(wildcard host/*.cpp)
KOBJ := $(patsubst %.cu,$(BUILD)/%.o,$(KSRC))
HOBJ := $(patsubst %.cu,$(BUILD)/%.o,$(filter %.cu,$(HSRC))) $(patsubst %.cpp,$(BUILD)/%.o,$(filter %.cpp,$(HSRC)))

all: $(BUILD)/libk31.so $(BUILD)/k31 tests

hostobjs: $(HOBJ)

$(BUILD)/k31: $(KOBJ) $(HOBJ)
	$(NVCC) $(ARCH) -o $@ $^ $(LDFLAGS)

HDRS := include/k31.h include/k31_p12.h include/k31_tree.h $(wildcard include/*.cuh) $(wildcard host/*.h)
# every object depends on every header so struct changes in include/ or host/*.h rebuild all users
$(BUILD)/%.o: %.cu $(HDRS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(BUILD)/host/s8_store.o: host/s8_store.cpp $(HDRS)
	@mkdir -p $(dir $@)
	g++ -O3 -march=armv8.2-a+crypto -std=c++17 -fPIC -Wall -Iinclude -Ihost -I/usr/local/cuda/include -I$(NCCL_HOME)/include -c $< -o $@

$(BUILD)/%.o: %.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -Xcompiler -march=armv8.2-a+crypto -x cu -c $< -o $@

$(BUILD)/libk31.so: $(KOBJ) $(filter-out $(BUILD)/host/main.o,$(HOBJ))
	$(NVCC) $(ARCH) -shared -o $@ $^ $(LDFLAGS)

TESTS :=
# each module adds its test binaries to TESTS in tests/<module>/module.mk
-include $(wildcard tests/*/module.mk)
tests: $(TESTS)

clean:
	rm -rf $(BUILD)

.PHONY: all tests clean hostobjs
