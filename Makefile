# 每个含 main 的 .cu 文件都是独立练习，无需逐个登记。
NVCC ?= nvcc
ARCH ?= sm_89
.DEFAULT_GOAL := help

.PHONY: help release debug run gdb test
help:
	@echo 'make course1/hello_world            编译优化版'
	@echo 'make run course1/hello_world        编译并运行'
	@echo 'make debug course1/hello_world      编译调试版'
	@echo 'make test course1/hello_world       运行调试版'
	@echo 'make gdb course1/hello_world        启动 CUDA-GDB'
	@echo '可追加 ARGS="17 33" 传入程序参数，或 ARCH=sm_89 指定架构'

# make run 路径 中的两个词都会被 Make 解析为目标。
ACTIONS := release debug run gdb test
EXERCISE := $(filter-out $(ACTIONS) help,$(MAKECMDGOALS))
ifneq ($(word 2,$(EXERCISE)),)
$(error 每次指定一个源码路径，程序参数请用 ARGS="...")
endif

ifneq ($(EXERCISE),)
STEM := $(patsubst %.cu,%,$(EXERCISE))
SRC := $(STEM).cu
RELEASE := build/$(ARCH)/release/$(STEM)
DEBUG := build/$(ARCH)/debug/$(STEM)

ifeq ($(wildcard $(SRC)),)
$(error 找不到 $(SRC)，请指定相对仓库根目录的源码路径)
endif

# 单独给路径时编译优化版，指定动作时由动作负责构建。
ifeq ($(filter %.cu,$(EXERCISE)),)
.PHONY: $(EXERCISE)
$(EXERCISE): $(if $(filter $(ACTIONS),$(MAKECMDGOALS)),,release) ;
else ifeq ($(filter $(ACTIONS),$(MAKECMDGOALS)),)
$(error 仅编译请用 make $(STEM) 或 make release $(SRC))
endif

release: $(RELEASE)
debug: $(DEBUG)

$(RELEASE): $(SRC) Makefile
	@mkdir -p $(@D)
	$(NVCC) -arch=$(ARCH) -O3 -lineinfo -MMD -MF $@.d -MT $@ $< -o $@

$(DEBUG): $(SRC) Makefile
	@mkdir -p $(@D)
	$(NVCC) -arch=$(ARCH) -g -G -O0 -MMD -MF $@.d -MT $@ $< -o $@

-include $(RELEASE).d $(DEBUG).d

run: $(RELEASE)
	$< $(ARGS)

test: $(DEBUG)
	$< $(ARGS)

gdb: $(DEBUG)
	cuda-gdb --args $< $(ARGS)
else ifneq ($(filter $(ACTIONS),$(MAKECMDGOALS)),)
$(error 请指定练习路径，例如 make run course1/hello_world)
endif
