# Builds everything the figure scripts need:
#   make ae        simulator (build/trace_demo), TACOS baseline (build/tacos_cli) and the native
#                  planners used by BALD, BALD-BT and Water (build/lib*.so)
#   make booksim   BookSim, used only for the predictions of the TPU figures
#   make clean     remove build/
# CXX comes from the environment (the conda compiler when the environment is active).

CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -pthread -march=native -flto -ffast-math
SRC_DIR = meshsim
BUILD_DIR = build
INCLUDES = -I$(SRC_DIR)

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT = dylib
SHARED_FLAGS = -dynamiclib
else
LIB_EXT = so
SHARED_FLAGS = -shared -fPIC
endif

TRACE_DEMO = $(BUILD_DIR)/trace_demo
TACOS_CLI = $(BUILD_DIR)/tacos_cli
BALD_LIB = $(BUILD_DIR)/libbald_backtrack.$(LIB_EXT)
WATER_LIB = $(BUILD_DIR)/libwater.$(LIB_EXT)

.PHONY: ae booksim clean trace_demo tacos_cli bald_cpp water_cpp
ae: trace_demo tacos_cli bald_cpp water_cpp
trace_demo: $(TRACE_DEMO)
tacos_cli: $(TACOS_CLI)
bald_cpp: $(BALD_LIB)
water_cpp: $(WATER_LIB)

$(TRACE_DEMO): demos/trace_demo.cpp $(SRC_DIR)/engine/simulation_engine.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@

TACOS_DIR = third_party/tacos
TACOS_SRCS = $(wildcard $(TACOS_DIR)/src/topology/*.cpp) \
             $(wildcard $(TACOS_DIR)/src/collective/*.cpp) \
             $(wildcard $(TACOS_DIR)/src/synthesizer/*.cpp) \
             $(wildcard $(TACOS_DIR)/src/event_queue/*.cpp)

$(TACOS_CLI): $(TACOS_DIR)/tacos_cli.cpp $(TACOS_SRCS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(TACOS_DIR)/include -I$(TACOS_DIR)/include/tacos $^ -o $@

# Built without -ffast-math and with -ffp-contract=off so that its double arithmetic matches
# the Python implementation bit for bit.
$(BALD_LIB): $(SRC_DIR)/engine/bald_backtrack.cpp $(SRC_DIR)/engine/bald_backtrack.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++17 -Wall -Wextra -O2 -pthread -ffp-contract=off $(INCLUDES) $(SHARED_FLAGS) $< -o $@

$(WATER_LIB): $(SRC_DIR)/engine/water.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++17 -Wall -Wextra -O3 $(SHARED_FLAGS) $< -o $@

booksim:
	$(MAKE) -C third_party/booksim/src

clean:
	rm -rf $(BUILD_DIR)
