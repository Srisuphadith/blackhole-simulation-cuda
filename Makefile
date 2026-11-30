# Black hole simulation — CUDA (GTX 1050, sm_61) vs CPU
# CUDA 12.4 does not support gcc 15 -> use g++-13 as host compiler
CXX      := g++-13
NVCC     ?= nvcc
ARCH     ?= sm_61

CXXFLAGS      = -std=c++17 -O3 -march=native -ffast-math -fopenmp -Wall -Wextra
# trusted reference: strict IEEE float, no fused multiply-add
CXXFLAGS_REF  = -std=c++17 -O2 -fno-fast-math -ffp-contract=off -fopenmp -Wall -Wextra
NVFLAGS       = -std=c++17 -O3 -arch=$(ARCH) -ccbin $(CXX) -Xptxas -v
NVFLAGS_FAST  = $(NVFLAGS) --use_fast_math
LDLIBS        = -lcudart -lX11 -lGL -fopenmp

BUILD = build
BIN   = $(BUILD)/blackhole
TEST  = $(BUILD)/test_physics
HDRS  = src/physics.h src/camera.h src/render.h src/kernels.h
OBJS  = $(BUILD)/main.o $(BUILD)/render_cpu.o $(BUILD)/render_ref.o \
        $(BUILD)/render_cuda.o $(BUILD)/kernel_baseline.o $(BUILD)/kernel_optimized.o

.PHONY: all debug test bench profile plots clean

all: $(BIN)

$(BIN): $(OBJS)
	$(CXX) -o $@ $^ $(LDLIBS)

$(BUILD)/render_ref.o: src/render_ref.cpp $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS_REF) -c $< -o $@

$(BUILD)/%.o: src/%.cpp $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# baseline kernel: IEEE-precise math (no --use_fast_math)
$(BUILD)/kernel_baseline.o: src/kernel_baseline.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@ 2> $(BUILD)/ptxas_baseline.log || (cat $(BUILD)/ptxas_baseline.log; false)
	@grep -E "registers" $(BUILD)/ptxas_baseline.log | sed 's/^/  baseline : /' || true

# optimized kernels: fast-math intrinsics
$(BUILD)/kernel_optimized.o: src/kernel_optimized.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS_FAST) -c $< -o $@ 2> $(BUILD)/ptxas_optimized.log || (cat $(BUILD)/ptxas_optimized.log; false)
	@grep -E "registers" $(BUILD)/ptxas_optimized.log | sed 's/^/  optimized: /' || true

$(BUILD)/render_cuda.o: src/render_cuda.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@ 2> $(BUILD)/ptxas_host.log || (cat $(BUILD)/ptxas_host.log; false)

# physics tests run on the CPU in strict IEEE math for reference accuracy
$(TEST): tests/test_physics.cpp $(HDRS) | $(BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -o $@ $<

debug: NVFLAGS = -std=c++17 -G -O0 -arch=$(ARCH) -ccbin $(CXX)
debug: NVFLAGS_FAST = -std=c++17 -G -O0 -arch=$(ARCH) -ccbin $(CXX) --use_fast_math
debug: CXXFLAGS = -std=c++17 -O0 -g -fopenmp -Wall -Wextra
debug: clean $(BIN)

# 1) physics vs. general relativity  2) every GPU variant vs. the strict CPU reference, 5 views
test: $(TEST) $(BIN)
	./$(TEST)
	./$(BIN) --compare --res 640x360 | tee results/compare.txt

bench: $(BIN)
	./scripts/bench.sh

profile: $(BIN)
	./scripts/profile.sh

plots:
	python3 scripts/plot.py

$(BUILD):
	mkdir -p $(BUILD) results

clean:
	rm -rf $(BUILD)
