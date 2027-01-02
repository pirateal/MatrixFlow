CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
TARGET := build/mf-vmm
.PHONY: all test probe kvm-smoke clean
all: $(TARGET)
$(TARGET): mf_vmm.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<
test: $(TARGET)
	./$(TARGET) --self-test
	@./$(TARGET) --probe
probe: $(TARGET)
	./$(TARGET) --probe
kvm-smoke: $(TARGET)
	./$(TARGET) --run
clean:
	rm -rf build
