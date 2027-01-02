CC ?= cc
PYTHON ?= python3
CLANG ?= clang
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
TARGET := build/mf-vmm
CONTROL_TARGET := build/mf-vmm-control
MOCK_TARGET := build/test-mock-kvm
ABI_TARGET := build/test-abi
SANITIZED_MOCK_TARGET := build/test-mock-kvm-sanitized
CONTROL_MOCK_TARGET := build/test-mock-control
CONTROL_MOCK_SANITIZED_TARGET := build/test-mock-control-sanitized
ABI_FUZZ_TARGET := build/fuzz-abi
PROTOCOL_FUZZ_TARGET := build/fuzz-protocol
CONTROL_FUZZ_TARGET := build/fuzz-control-server
VSWITCH_TARGET := build/test-vswitch
VSWITCHD_TARGET := build/mf-vswitchd
.PHONY: all test probe vswitchd vswitch-test guest-initramfs-test guest-initramfs mock-test abi-test abi-fuzz-test protocol-fuzz-smoke control-protocol-fuzz-smoke sanitized-test control-mock-test control-mock-sanitized-test control-test service-test e2e-test kvm-smoke clean
all: $(TARGET) $(CONTROL_TARGET) $(VSWITCHD_TARGET)
$(TARGET): mf_vmm.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<
$(CONTROL_TARGET): mf_vmm_control.c mf_vmm_abi.h
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ mf_vmm_control.c
$(MOCK_TARGET): test_mock_kvm.c mf_vmm.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ test_mock_kvm.c
$(VSWITCHD_TARGET): mf_vswitchd.c mf_vswitch.c mf_vswitch.h
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ mf_vswitchd.c mf_vswitch.c
$(VSWITCH_TARGET): test_vswitch.c mf_vswitch.c mf_vswitch.h
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ test_vswitch.c mf_vswitch.c
$(ABI_TARGET): test_abi.c mf_vmm_abi.h
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ test_abi.c
$(SANITIZED_MOCK_TARGET): test_mock_kvm.c mf_vmm.c
	mkdir -p build
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ test_mock_kvm.c
$(CONTROL_MOCK_TARGET): test_mock_control.c mf_vmm_control.c mf_vmm_abi.h
	mkdir -p build
	$(CC) $(CFLAGS) -pthread -o $@ test_mock_control.c
mock-test: $(MOCK_TARGET)
	./$(MOCK_TARGET)
abi-test: $(ABI_TARGET)
	./$(ABI_TARGET)
$(ABI_FUZZ_TARGET): fuzz_abi.c mf_vmm_abi.h
	mkdir -p build
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ fuzz_abi.c
abi-fuzz-test: $(ABI_FUZZ_TARGET)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./$(ABI_FUZZ_TARGET)
$(PROTOCOL_FUZZ_TARGET): fuzz_protocol_libfuzzer.c mf_vmm_abi.h
	mkdir -p build
	$(CLANG) -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -o $@ fuzz_protocol_libfuzzer.c
protocol-fuzz-smoke: $(PROTOCOL_FUZZ_TARGET)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./$(PROTOCOL_FUZZ_TARGET) -runs=50000 -max_len=128 -timeout=2
$(CONTROL_FUZZ_TARGET): fuzz_control_server.c mf_vmm_control.c mf_vmm_abi.h
	mkdir -p build
	$(CLANG) -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -pthread -o $@ fuzz_control_server.c
control-protocol-fuzz-smoke: $(CONTROL_FUZZ_TARGET)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./$(CONTROL_FUZZ_TARGET) -runs=100000 -max_len=64 -timeout=2
sanitized-test: $(SANITIZED_MOCK_TARGET)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./$(SANITIZED_MOCK_TARGET)
vswitchd: $(VSWITCHD_TARGET)
vswitch-test: $(VSWITCH_TARGET)
	./$(VSWITCH_TARGET)
control-mock-test: $(CONTROL_MOCK_TARGET)
	./$(CONTROL_MOCK_TARGET)
$(CONTROL_MOCK_SANITIZED_TARGET): test_mock_control.c mf_vmm_control.c mf_vmm_abi.h
	mkdir -p build
	$(CC) $(CFLAGS) -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ test_mock_control.c
control-mock-sanitized-test: $(CONTROL_MOCK_SANITIZED_TARGET)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./$(CONTROL_MOCK_SANITIZED_TARGET)
control-test: $(CONTROL_TARGET)
	$(PYTHON) -m unittest -v test_native_vmm_control.py
service-test:
	$(PYTHON) -m unittest -v test_native_vmm_service.py
e2e-test: $(TARGET) $(CONTROL_TARGET)
	$(PYTHON) -m unittest -v test_native_vmm_e2e.py
test: $(TARGET) $(CONTROL_TARGET) vswitch-test mock-test abi-test abi-fuzz-test protocol-fuzz-smoke control-protocol-fuzz-smoke sanitized-test control-mock-test control-mock-sanitized-test control-test service-test e2e-test
	./$(TARGET) --self-test
	@./$(TARGET) --probe
probe: $(TARGET)
	./$(TARGET) --probe
guest-initramfs-test:
	cd guest_initramfs && $(PYTHON) -m unittest -v test_build_initramfs.py
guest-initramfs:
	test -x "$(BUSYBOX)"
	$(PYTHON) guest_initramfs/build_initramfs.py --busybox "$(BUSYBOX)" --output build/matrixflow-guest-initramfs.cpio
kvm-smoke: $(TARGET)
	./$(TARGET) --run
clean:
	rm -rf build
