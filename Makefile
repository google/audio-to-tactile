# Copyright 2019-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

BUILD_DIR ?= build
CFLAGS += -O3 -g -std=c89 -I. -I./src -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Wno-sign-compare
CXXFLAGS += -O3 -g -std=c++11 -I. -I./src -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Wno-sign-compare -Wno-enum-compare
LDFLAGS += -lm

PYTHON ?= python3

# Auto-detect optional system libraries via pkg-config (override on the command
# line, e.g. `make HAVE_PORTAUDIO=1 HAVE_SDL2=1`).
HAVE_PORTAUDIO ?= $(shell pkg-config --exists portaudio-2.0 2>/dev/null && echo 1 || echo 0)
HAVE_SDL2 ?= $(shell pkg-config --exists sdl2 2>/dev/null && echo 1 || echo 0)
HAVE_NCURSES ?= $(shell pkg-config --exists ncurses 2>/dev/null && echo 1 || echo 0)

PORTAUDIO_CFLAGS := $(shell pkg-config --cflags portaudio-2.0 2>/dev/null)
PORTAUDIO_LIBS := $(or $(shell pkg-config --libs portaudio-2.0 2>/dev/null),-lportaudio)
SDL2_CFLAGS := $(shell pkg-config --cflags sdl2 2>/dev/null)
SDL2_LIBS := $(or $(shell pkg-config --libs sdl2 2>/dev/null),-lSDL2)
NCURSES_CFLAGS := $(shell pkg-config --cflags ncurses 2>/dev/null)
NCURSES_LIBS := $(or $(shell pkg-config --libs ncurses 2>/dev/null),-lncurses)

# Lazy-evaluated Python/NumPy include flags for Python C extensions.
PYTHON_INCLUDES = $(shell $(PYTHON) -c "import sysconfig; inc = sysconfig.get_path('include'); plat = sysconfig.get_path('platinclude'); print('-I' + inc + ((' -I' + plat) if plat and plat != inc else ''))") $(shell $(PYTHON) -c "import numpy; print('-I' + numpy.get_include())" 2>/dev/null)
PYTHON_BINDINGS_CFLAGS = $(PYTHON_INCLUDES) -Wno-missing-field-initializers -Wno-cast-function-type $(filter-out -std=c89,$(CFLAGS))

# Core static libraries (mirroring root BUILD).
DSP_SRCS := $(sort $(wildcard src/dsp/*.c))
FRONTEND_SRCS := $(sort $(wildcard src/frontend/*.c))
MUX_SRCS := $(sort $(wildcard src/mux/*.c))
PHONETICS_SRCS := $(sort $(wildcard src/phonetics/*.c))
TACTILE_SRCS := $(sort $(wildcard src/tactile/*.c))
CPP_SRCS := $(sort $(wildcard src/cpp/*.cpp))

DSP_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(DSP_SRCS))
FRONTEND_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(FRONTEND_SRCS))
MUX_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(MUX_SRCS))
PHONETICS_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(PHONETICS_SRCS))
TACTILE_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(TACTILE_SRCS))
CPP_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))

DSP_PIC_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.PICo,$(DSP_SRCS))
FRONTEND_PIC_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.PICo,$(FRONTEND_SRCS))
MUX_PIC_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.PICo,$(MUX_SRCS))
PHONETICS_PIC_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.PICo,$(PHONETICS_SRCS))
TACTILE_PIC_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.PICo,$(TACTILE_SRCS))

LIBDSP := $(BUILD_DIR)/libdsp.a
LIBFRONTEND := $(BUILD_DIR)/libfrontend.a
LIBMUX := $(BUILD_DIR)/libmux.a
LIBPHONETICS := $(BUILD_DIR)/libphonetics.a
LIBTACTILE := $(BUILD_DIR)/libtactile.a
LIBCPP := $(BUILD_DIR)/libcpp.a

LIBDSP_PIC := $(BUILD_DIR)/libdsp.PICa
LIBFRONTEND_PIC := $(BUILD_DIR)/libfrontend.PICa
LIBMUX_PIC := $(BUILD_DIR)/libmux.PICa
LIBPHONETICS_PIC := $(BUILD_DIR)/libphonetics.PICa
LIBTACTILE_PIC := $(BUILD_DIR)/libtactile.PICa

CORE_LIBS := $(LIBDSP) $(LIBFRONTEND) $(LIBMUX) $(LIBPHONETICS) $(LIBTACTILE) $(LIBCPP)

# Programs.
CORE_PROGRAMS := run_demuxer_on_wav run_muxer_on_wav
PORTAUDIO_PROGRAMS := play_buzz run_tactile_methods
SDL2_PORTAUDIO_PROGRAMS := run_tactile_processor tactometer
NCURSES_PORTAUDIO_PROGRAMS := tactophone

PROGRAMS := $(CORE_PROGRAMS)
ifeq ($(HAVE_PORTAUDIO),1)
PROGRAMS += $(PORTAUDIO_PROGRAMS)
ifeq ($(HAVE_SDL2),1)
PROGRAMS += $(SDL2_PORTAUDIO_PROGRAMS)
endif
ifeq ($(HAVE_NCURSES),1)
PROGRAMS += $(NCURSES_PORTAUDIO_PROGRAMS)
endif
endif

# Python C extensions (built in-place for `PYTHONPATH=. python3 ...`).
CORE_PYTHON_EXTENSIONS := \
	extras/python/fast_fun_python_bindings.so \
	extras/python/q_resampler_python_bindings.so \
	extras/python/wav_io_python_bindings.so \
	extras/python/frontend.so \
	extras/python/phonetics/classify_phoneme.so \
	extras/python/phonetics/embed_vowel.so \
	extras/python/tactile/enveloper.so \
	extras/python/tactile/post_processor.so \
	extras/python/tactile/tactile_processor.so

PORTAUDIO_PYTHON_EXTENSIONS := extras/python/tactile/tactile_worker.so

PYTHON_EXTENSIONS := $(CORE_PYTHON_EXTENSIONS)
ifeq ($(HAVE_PORTAUDIO),1)
PYTHON_EXTENSIONS += $(PORTAUDIO_PYTHON_EXTENSIONS)
endif

# C and C++ unit tests.
DSP_TESTS := $(patsubst extras/test/dsp/%.c,%,$(sort $(wildcard extras/test/dsp/*_test.c)))
FRONTEND_TESTS := $(patsubst extras/test/frontend/%.c,%,$(sort $(wildcard extras/test/frontend/*_test.c)))
MUX_TESTS := $(patsubst extras/test/mux/%.c,%,$(sort $(wildcard extras/test/mux/*_test.c)))
PHONETICS_TESTS := $(patsubst extras/test/phonetics/%.c,%,$(sort $(wildcard extras/test/phonetics/*_test.c)))
TACTILE_TESTS := $(patsubst extras/test/tactile/%.c,%,$(sort $(wildcard extras/test/tactile/*_test.c)))
CPP_TESTS := $(patsubst extras/test/cpp/%.cpp,%,$(sort $(wildcard extras/test/cpp/*_test.cpp)))
TOOL_TESTS := channel_map_tui_test util_test
REFERENCE_TESTS := bratakos2001_test yuan2005_test phoneme_code_test tactile_player_test tactophone_lesson_test
OPTIONAL_TESTS := tactophone_engine_test

TESTS := $(DSP_TESTS) $(FRONTEND_TESTS) $(MUX_TESTS) $(PHONETICS_TESTS) $(TACTILE_TESTS) $(CPP_TESTS) $(TOOL_TESTS) $(REFERENCE_TESTS)
ifeq ($(HAVE_PORTAUDIO),1)
ifeq ($(HAVE_NCURSES),1)
TESTS += $(OPTIONAL_TESTS)
endif
endif

# Standalone Python unit tests (excluding tests requiring optional packages like absl/sklearn).
PYTHON_TESTS := \
	extras/python/dsp_test.py \
	extras/python/plot_test.py \
	extras/python/phonetics/classify_phoneme_test.py \
	extras/python/phonetics/embed_vowel_test.py \
	extras/python/phonetics/read_nist_sphere_test.py \
	extras/python/phonetics/sliding_window_test.py \
	extras/python/tactile/enveloper_test.py \
	extras/python/tactile/tactile_processor_test.py \
	extras/python/tactile/tap_out_test.py \
	extras/test/arduino_format_test.py

# Object lists for tools and reference binaries.
TACTOPHONE_COMMON_OBJS := $(addprefix $(BUILD_DIR)/, \
	extras/references/taps/tactophone_engine.o \
	extras/references/taps/phoneme_code.o \
	extras/references/taps/tactophone_lesson.o \
	extras/references/taps/tactile_player.o \
	extras/tools/channel_map_tui.o \
	extras/tools/util.o)

TACTOPHONE_OBJS := $(addprefix $(BUILD_DIR)/, \
	extras/references/taps/tactophone_main.o \
	extras/references/taps/tactophone.o \
	extras/references/taps/tactophone_state_main_menu.o \
	extras/references/taps/tactophone_state_free_play.o \
	extras/references/taps/tactophone_state_test_tactors.o \
	extras/references/taps/tactophone_state_begin_lesson.o \
	extras/references/taps/tactophone_state_lesson_trial.o \
	extras/references/taps/tactophone_state_lesson_review.o \
	extras/references/taps/tactophone_state_lesson_done.o) \
	$(TACTOPHONE_COMMON_OBJS)

RUN_TACTILE_PROCESSOR_OBJS := $(addprefix $(BUILD_DIR)/, \
	extras/tools/run_tactile_processor.o \
	extras/tools/run_tactile_processor_bracelet_assets.o \
	extras/tools/run_tactile_processor_sleeve_assets.o \
	extras/tools/channel_map_tui.o \
	extras/tools/portaudio_device.o \
	extras/tools/util.o \
	extras/tools/sdl/basic_sdl_app.o \
	extras/tools/sdl/texture_from_rle_data.o \
	extras/tools/sdl/window_icon.o)

TACTOMETER_OBJS := $(addprefix $(BUILD_DIR)/, \
	extras/tools/tactometer.o \
	extras/tools/portaudio_device.o \
	extras/tools/util.o \
	extras/tools/sdl/basic_sdl_app.o \
	extras/tools/sdl/draw_text.o \
	extras/tools/sdl/window_icon.o)

RUN_TACTILE_METHODS_OBJS := $(addprefix $(BUILD_DIR)/, \
	extras/tools/run_tactile_methods.o \
	extras/tools/channel_map_tui.o \
	extras/tools/portaudio_device.o \
	extras/tools/util.o \
	extras/references/bratakos2001/bratakos2001.o \
	extras/references/yuan2005/yuan2005.o)

PLAY_BUZZ_OBJS := $(addprefix $(BUILD_DIR)/, \
	extras/tools/play_buzz.o \
	extras/tools/portaudio_device.o \
	extras/tools/util.o)

MD_FILES := $(shell find . -maxdepth 5 -not -path './$(BUILD_DIR)/*' -type f -name '*.md')
HTML_FILES := $(patsubst %.md, %.html, $(MD_FILES))

.PHONY: all check check-python clean default doc libs python_extensions test
default: $(CORE_LIBS) $(PROGRAMS)
all: $(CORE_LIBS) $(PROGRAMS) $(TESTS) $(PYTHON_EXTENSIONS)
libs: $(CORE_LIBS)
python_extensions: $(PYTHON_EXTENSIONS)

# Core archives.
$(LIBDSP): $(DSP_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBFRONTEND): $(FRONTEND_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBMUX): $(MUX_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBPHONETICS): $(PHONETICS_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBTACTILE): $(TACTILE_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBCPP): $(CPP_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBDSP_PIC): $(DSP_PIC_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBFRONTEND_PIC): $(FRONTEND_PIC_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBMUX_PIC): $(MUX_PIC_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBPHONETICS_PIC): $(PHONETICS_PIC_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(LIBTACTILE_PIC): $(TACTILE_PIC_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

# Programs.
run_demuxer_on_wav: $(BUILD_DIR)/extras/tools/run_demuxer_on_wav.o $(BUILD_DIR)/extras/tools/util.o $(LIBMUX) $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

run_muxer_on_wav: $(BUILD_DIR)/extras/tools/run_muxer_on_wav.o $(BUILD_DIR)/extras/tools/util.o $(LIBMUX) $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

play_buzz: $(PLAY_BUZZ_OBJS) $(LIBDSP)
	$(CC) $^ $(PORTAUDIO_LIBS) $(LDFLAGS) -o $@

run_tactile_methods: $(RUN_TACTILE_METHODS_OBJS) $(LIBTACTILE) $(LIBPHONETICS) $(LIBFRONTEND) $(LIBDSP)
	$(CC) $^ $(PORTAUDIO_LIBS) $(LDFLAGS) -o $@

run_tactile_processor: $(RUN_TACTILE_PROCESSOR_OBJS) $(LIBTACTILE) $(LIBPHONETICS) $(LIBFRONTEND) $(LIBDSP)
	$(CC) $^ $(SDL2_LIBS) $(PORTAUDIO_LIBS) $(LDFLAGS) -o $@

tactometer: $(TACTOMETER_OBJS) $(LIBDSP)
	$(CC) $^ $(SDL2_LIBS) $(PORTAUDIO_LIBS) $(LDFLAGS) -o $@

tactophone: $(TACTOPHONE_OBJS) $(LIBDSP)
	$(CC) $^ $(PORTAUDIO_LIBS) $(NCURSES_LIBS) -pthread $(LDFLAGS) -o $@

# Python C extensions.
extras/python/fast_fun_python_bindings.so: $(BUILD_DIR)/extras/python/fast_fun_python_bindings.PICo $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(LDFLAGS) -o $@

extras/python/q_resampler_python_bindings.so: $(BUILD_DIR)/extras/python/q_resampler_python_bindings.PICo $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(LDFLAGS) -o $@

extras/python/wav_io_python_bindings.so: $(BUILD_DIR)/extras/python/wav_io_python_bindings.PICo $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(LDFLAGS) -o $@

extras/python/frontend.so: $(BUILD_DIR)/extras/python/frontend_python_bindings.PICo $(LIBFRONTEND_PIC) $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(LDFLAGS) -o $@

extras/python/phonetics/classify_phoneme.so: $(BUILD_DIR)/extras/python/phonetics/classify_phoneme_python_bindings.PICo $(LIBPHONETICS_PIC) $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(LDFLAGS) -o $@

extras/python/phonetics/embed_vowel.so: $(BUILD_DIR)/extras/python/phonetics/embed_vowel_python_bindings.PICo $(LIBPHONETICS_PIC) $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(LDFLAGS) -o $@

extras/python/tactile/enveloper.so: $(BUILD_DIR)/extras/python/tactile/enveloper_python_bindings.PICo $(LIBTACTILE_PIC) $(LIBPHONETICS_PIC) $(LIBFRONTEND_PIC) $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(LDFLAGS) -o $@

extras/python/tactile/post_processor.so: $(BUILD_DIR)/extras/python/tactile/post_processor_python_bindings.PICo $(LIBTACTILE_PIC) $(LIBPHONETICS_PIC) $(LIBFRONTEND_PIC) $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(LDFLAGS) -o $@

extras/python/tactile/tactile_processor.so: $(BUILD_DIR)/extras/python/tactile/tactile_processor_python_bindings.PICo $(LIBTACTILE_PIC) $(LIBPHONETICS_PIC) $(LIBFRONTEND_PIC) $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(LDFLAGS) -o $@

extras/python/tactile/tactile_worker.so: $(BUILD_DIR)/extras/python/tactile/tactile_worker_python_bindings.PICo $(BUILD_DIR)/extras/python/tactile/tactile_worker.PICo $(BUILD_DIR)/extras/tools/channel_map_tui.PICo $(BUILD_DIR)/extras/tools/portaudio_device.PICo $(BUILD_DIR)/extras/tools/util.PICo $(LIBTACTILE_PIC) $(LIBPHONETICS_PIC) $(LIBFRONTEND_PIC) $(LIBDSP_PIC)
	$(CC) $^ -shared -fPIC $(PORTAUDIO_LIBS) -pthread $(LDFLAGS) -o $@

# C and C++ unit tests.
$(DSP_TESTS): %: $(BUILD_DIR)/extras/test/dsp/%.o $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

$(FRONTEND_TESTS): %: $(BUILD_DIR)/extras/test/frontend/%.o $(LIBFRONTEND) $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

$(MUX_TESTS): %: $(BUILD_DIR)/extras/test/mux/%.o $(LIBMUX) $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

$(PHONETICS_TESTS): %: $(BUILD_DIR)/extras/test/phonetics/%.o $(LIBPHONETICS) $(LIBFRONTEND) $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

$(TACTILE_TESTS): %: $(BUILD_DIR)/extras/test/tactile/%.o $(BUILD_DIR)/extras/tools/util.o $(LIBTACTILE) $(LIBPHONETICS) $(LIBFRONTEND) $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

$(CPP_TESTS): %: $(BUILD_DIR)/extras/test/cpp/%.o $(BUILD_DIR)/extras/tools/channel_map_tui.o $(BUILD_DIR)/extras/tools/util.o $(LIBCPP) $(LIBTACTILE) $(LIBPHONETICS) $(LIBFRONTEND) $(LIBDSP)
	$(CXX) $^ $(LDFLAGS) -o $@

channel_map_tui_test: $(BUILD_DIR)/extras/tools/channel_map_tui_test.o $(BUILD_DIR)/extras/tools/channel_map_tui.o $(BUILD_DIR)/extras/tools/util.o $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

util_test: $(BUILD_DIR)/extras/tools/util_test.o $(BUILD_DIR)/extras/tools/util.o $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

bratakos2001_test: $(BUILD_DIR)/extras/references/bratakos2001/bratakos2001_test.o $(BUILD_DIR)/extras/references/bratakos2001/bratakos2001.o $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

yuan2005_test: $(BUILD_DIR)/extras/references/yuan2005/yuan2005_test.o $(BUILD_DIR)/extras/references/yuan2005/yuan2005.o $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

phoneme_code_test: $(BUILD_DIR)/extras/references/taps/phoneme_code_test.o $(BUILD_DIR)/extras/references/taps/phoneme_code.o $(BUILD_DIR)/extras/tools/util.o $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

tactile_player_test: $(BUILD_DIR)/extras/references/taps/tactile_player_test.o $(BUILD_DIR)/extras/references/taps/tactile_player.o $(LIBDSP)
	$(CC) $^ -pthread $(LDFLAGS) -o $@

tactophone_lesson_test: $(BUILD_DIR)/extras/references/taps/tactophone_lesson_test.o $(BUILD_DIR)/extras/references/taps/tactophone_lesson.o $(LIBDSP)
	$(CC) $^ $(LDFLAGS) -o $@

tactophone_engine_test: $(BUILD_DIR)/extras/references/taps/tactophone_engine_test.o $(TACTOPHONE_COMMON_OBJS) $(LIBDSP)
	$(CC) $^ $(PORTAUDIO_LIBS) $(NCURSES_LIBS) -pthread $(LDFLAGS) -o $@

# Target-specific cflags for optional system libraries.
$(BUILD_DIR)/extras/tools/portaudio_device.o \
$(BUILD_DIR)/extras/tools/portaudio_device.PICo \
$(BUILD_DIR)/extras/tools/play_buzz.o \
$(BUILD_DIR)/extras/tools/run_tactile_methods.o \
$(BUILD_DIR)/extras/python/tactile/tactile_worker.PICo \
$(BUILD_DIR)/extras/python/tactile/tactile_worker_python_bindings.PICo: CFLAGS += $(PORTAUDIO_CFLAGS)

$(BUILD_DIR)/extras/tools/sdl/%.o: CFLAGS += $(SDL2_CFLAGS)
$(BUILD_DIR)/extras/tools/run_tactile_processor.o \
$(BUILD_DIR)/extras/tools/tactometer.o: CFLAGS += $(SDL2_CFLAGS) $(PORTAUDIO_CFLAGS)

$(BUILD_DIR)/extras/references/taps/tactophone%.o: CFLAGS += $(PORTAUDIO_CFLAGS) $(NCURSES_CFLAGS)

# Compilation rules.
$(BUILD_DIR)/extras/python/%_python_bindings.PICo: extras/python/%_python_bindings.c
	@mkdir -p $(dir $@)
	$(CC) -fPIC $(PYTHON_BINDINGS_CFLAGS) -MMD -MP -c -o $@ $<

$(BUILD_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -MMD -MP -c -o $@ $<

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -c -o $@ $<

$(BUILD_DIR)/%.PICo: %.c
	@mkdir -p $(dir $@)
	$(CC) -fPIC $(CFLAGS) -MMD -MP -c -o $@ $<

check: $(TESTS)
	@failed=0; \
	for name in $(TESTS); do \
		echo "./$$name"; \
		./$$name || { echo "FAILED: $$name"; failed=1; }; \
	done; \
	if [ "$$failed" -ne 0 ]; then exit 1; fi; \
	echo ""; \
	echo "**** All $$(echo $(TESTS) | wc -w) C/C++ tests pass ****"

test: check

check-python: $(CORE_PYTHON_EXTENSIONS)
	@failed=0; \
	for test in $(PYTHON_TESTS); do \
		echo "PYTHONPATH=. $(PYTHON) $$test"; \
		PYTHONPATH=. $(PYTHON) "$$test" || { echo "FAILED: $$test"; failed=1; }; \
	done; \
	if [ "$$failed" -ne 0 ]; then exit 1; fi; \
	echo ""; \
	echo "**** All $$(echo $(PYTHON_TESTS) | wc -w) Python tests pass ****"

clean:
	$(RM) -r -- $(BUILD_DIR)
	$(RM) -- $(CORE_PROGRAMS) $(PORTAUDIO_PROGRAMS) $(SDL2_PORTAUDIO_PROGRAMS) $(NCURSES_PORTAUDIO_PROGRAMS) $(CORE_PYTHON_EXTENSIONS) $(PORTAUDIO_PYTHON_EXTENSIONS) $(TESTS) $(OPTIONAL_TESTS)

doc: $(HTML_FILES)

%.html: %.md
	pandoc -s $< -o $@

-include $(shell test -d $(BUILD_DIR) && find $(BUILD_DIR) -type f -name '*.d' 2>/dev/null)
