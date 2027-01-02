CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
TARGET := build/mf-vmm
MOCK_TARGET := build/test-mock-kvm
ABI_TARGET := build/test-abi
SANITIZED_MOCK_TARGET := build/test-mock-kvm-sanitized
.PHONY: all test probe mock-test abi-test sanitized-test kvm-smoke clean
all: $(TARGET)
$(TARGET): mf_vmm.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<
$(MOCK_TARGET): test_mock_kvm.c mf_vmm.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ test_mock_kvm.c
$(ABI_TARGET): test_abi.c mf_vmm_abi.h
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ test_abi.c
$(SANITIZED_MOCK_TARGET): test_mock_kvm.c mf_vmm.c
	mkdir -p build
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ test_mock_kvm.c
mock-test: $(MOCK_TARGET)
	./$(MOCK_TARGET)
abi-test: $(ABI_TARGET)
	./$(ABI_TARGET)
sanitized-test: $(SANITIZED_MOCK_TARGET)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./$(SANITIZED_MOCK_TARGET)
test: $(TARGET) mock-test abi-test sanitized-test
	./$(TARGET) --self-test
	@./$(TARGET) --probe
probe: $(TARGET)
	./$(TARGET) --probe
kvm-smoke: $(TARGET)
	./$(TARGET) --run
clean:
	rm -rf build
