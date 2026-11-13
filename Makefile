# Black hole simulation — CUDA (GTX 1050, sm_61) vs CPU
# CUDA 12.4 does not support gcc 15 -> use g++-13 as host compiler
CXX      ?= g++-13
ifeq ($(origin CXX),default)
CXX      := g++-13
endif
NVCC     ?= nvcc
ARCH     ?= sm_61

CXXFLAGS  = -std=c++17 -O3 -march=native -ffast-math -fopenmp -Wall -Wextra
NVFLAGS   = -std=c++17 -O3 -arch=$(ARCH) --use_fast_math -ccbin $(CXX) -Xptxas -v
LDLIBS    = -lcudart -lX11 -lGL -fopenmp

BUILD = build
BIN   = $(BUILD)/blackhole
TEST  = $(BUILD)/test_physics
HDRS  = src/physics.h src/camera.h src/render.h
OBJS  = $(BUILD)/main.o $(BUILD)/render_cpu.o $(BUILD)/render_cuda.o

.PHONY: all debug test bench clean

all: $(BIN)

$(BIN): $(OBJS)
	$(CXX) -o $@ $^ $(LDLIBS)

$(BUILD)/%.o: src/%.cpp $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/render_cuda.o: src/render_cuda.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@ 2> $(BUILD)/ptxas.log || (cat $(BUILD)/ptxas.log; false)
	@grep -E "registers|spill" $(BUILD)/ptxas.log | sed 's/^/  /' || true

# physics tests run on the CPU in strict IEEE math (no -ffast-math) for reference accuracy
$(TEST): tests/test_physics.cpp $(HDRS) | $(BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -o $@ $<

debug: NVFLAGS = -std=c++17 -G -O0 -arch=$(ARCH) -ccbin $(CXX)
debug: CXXFLAGS = -std=c++17 -O0 -g -fopenmp -Wall -Wextra
debug: clean $(BIN)

test: $(TEST) $(BIN)
	./$(TEST)
	./$(BIN) --compare --res 640x360

bench: $(BIN)
	./scripts/bench.sh

$(BUILD):
	mkdir -p $(BUILD) results

clean:
	rm -rf $(BUILD)
