// Fair single-port arbiter between the CPU's already-arbitrated memory
// request channel and the NPU's 16-bit word-read channel.
// CPU fetch/data transactions are represented by one CPU request channel;
// NPU requests are read-only. At most one client is accepted each cycle.
module matrixflow_cpu_npu_ram_arbiter (
    input  wire        clk,
    input  wire        reset,

    input  wire        cpu_valid,
    input  wire        cpu_access_kind,
    input  wire        cpu_write_enable,
    input  wire [7:0]  cpu_address,
    input  wire [15:0] cpu_write_data,
    output wire        cpu_ready,
    output wire [15:0] cpu_read_data,

    input  wire        npu_valid,
    input  wire [7:0]  npu_address,
    output wire        npu_ready,
    output wire [15:0] npu_read_data,

    output wire        ram_valid,
    output wire        ram_access_kind,
    output wire        ram_write_enable,
    output wire [7:0]  ram_address,
    output wire [15:0] ram_write_data,
    input  wire        ram_ready,
    input  wire [15:0] ram_read_data
);
    reg prefer_npu;
    wire grant_cpu = cpu_valid && (!npu_valid || !prefer_npu);
    wire grant_npu = npu_valid && (!cpu_valid || prefer_npu);

    assign ram_valid = grant_cpu || grant_npu;
    assign ram_access_kind = grant_npu ? 1'b1 : cpu_access_kind;
    assign ram_write_enable = grant_cpu && cpu_write_enable;
    assign ram_address = grant_npu ? npu_address : cpu_address;
    assign ram_write_data = cpu_write_data;

    assign cpu_ready = grant_cpu && ram_ready;
    assign npu_ready = grant_npu && ram_ready;
    assign cpu_read_data = ram_read_data;
    assign npu_read_data = ram_read_data;

    always @(posedge clk) begin
        if (reset)
            prefer_npu <= 1'b0;
        else if (ram_valid && ram_ready)
            prefer_npu <= grant_cpu;
    end
endmodule
