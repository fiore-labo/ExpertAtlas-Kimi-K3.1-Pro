# PEX (host/pex.h): the Pendant node daemon build/tests/pex/pexd (links the engine's kernels and host objects except main)
PEXD_OBJS := $(KOBJ) $(filter-out $(BUILD)/host/main.o,$(HOBJ))

$(BUILD)/tests/pex/pexd.o: tests/pex/pexd.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -x cu -c $< -o $@

$(BUILD)/tests/pex/pexd: $(BUILD)/tests/pex/pexd.o $(PEXD_OBJS)
	$(NVCC) $(ARCH) -o $@ $^ $(LDFLAGS)

TESTS += $(BUILD)/tests/pex/pexd

pexd: $(BUILD)/tests/pex/pexd

.PHONY: pexd
