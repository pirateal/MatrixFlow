CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
TARGET := build/mf-vmm
MOCK_TARGET := build/test-mock-kvm
.PHONY: all test probe mock-test kvm-smoke clean
all: $(TARGET)
$(TARGET): mf_vmm.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<
$(MOCK_TARGET): test_mock_kvm.c mf_vmm.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ test_mock_kvm.c
mock-test: $(MOCK_TARGET)
	./$(MOCK_TARGET)
test: $(TARGET) mock-test
	./$(TARGET) --self-test
	@./$(TARGET) --probe
probe: $(TARGET)
	./$(TARGET) --probe
kvm-smoke: $(TARGET)
	./$(TARGET) --run
clean:
	rm -rf build
