// MatrixFlow CPU + FP4/lattice NPU proof-of-integration SoC.
//
// The CPU is unchanged architecturally. Its internal RAM is disabled via
// EXTERNAL_MEMORY and its existing fetch/data controller presents one request
// stream to a fair two-master RAM arbiter. The NPU requests 16-bit words via
// its 64-to-16 bridge. MMIO is decoded on CPU data transactions only.
module matrixflow_cpu_npu_soc #(
    parameter integer GRID_W = 4,
    parameter integer GRID_H = 3,
    parameter integer PE_COUNT = GRID_W * GRID_H,
    parameter integer RAM_WAIT_CYCLES = 0,
    parameter integer RF_LAYOUT = 0,
    parameter integer ALU_LAYOUT = 0
) (
    input  wire clk,
    input  wire reset,

    output wire [7:0] debug_pc,
    output wire debug_cpu_halted,
    output wire [127:0] debug_cpu_registers,
    output wire [7:0] debug_stack_pointer,
    output wire debug_stack_fault,
    output wire debug_cpu_fault,

    output wire debug_npu_busy,
    output reg  debug_npu_done,
    output reg  debug_npu_error,
    output reg  debug_npu_results_valid,
    output reg  debug_npu_event_valid,

    output wire [PE_COUNT*4-1:0] debug_npu_fp4_results,
    output wire [PE_COUNT*16-1:0] debug_npu_accumulators,
    output wire [PE_COUNT*3-1:0] debug_npu_flags,
    output wire debug_thermal_busy,
    output wire debug_thermal_done,
    output wire debug_thermal_error,
    output wire [5:0] debug_thermal_steps_completed,
    output wire [95:0] debug_thermal_result_q2
);
    localparam [7:0] MMIO_CONTROL = 8'hE0;
    localparam [7:0] MMIO_ACT_BASE = 8'hE1;
    localparam [7:0] MMIO_WEIGHT_BASE = 8'hE2;
    localparam [7:0] MMIO_PE_SELECT = 8'hE3;
    localparam [7:0] MMIO_RESULT = 8'hE4;
    localparam [7:0] MMIO_ACCUM = 8'hE5;
    localparam [7:0] MMIO_EVENT = 8'hE6;
    // Resident thermal job: byte-indexed Q2 state window.
    localparam [7:0] MMIO_THERMAL_CONTROL = 8'hE8;
    localparam [7:0] MMIO_THERMAL_INDEX = 8'hE9;
    localparam [7:0] MMIO_THERMAL_DATA = 8'hEA;
    localparam [7:0] MMIO_THERMAL_STATUS = 8'hEB;

    wire [7:0] cpu_mem_addr;
    wire [15:0] cpu_mem_wdata;
    wire cpu_mem_we;
    wire cpu_mem_kind;
    wire cpu_mem_valid;
    wire cpu_mem_ready;
    wire [15:0] cpu_mem_rdata;

    wire cpu_ram_valid = cpu_mem_valid && !cpu_mmio_select;
    wire cpu_ram_ready;
    wire [15:0] cpu_ram_rdata;

    wire mmio_range = (cpu_mem_addr >= 8'hE0) && (cpu_mem_addr <= 8'hEF);
    wire cpu_mmio_select = cpu_mem_valid && cpu_mem_kind && mmio_range;
    wire mmio_start_command = cpu_mmio_select && cpu_mem_we &&
                              (cpu_mem_addr == MMIO_CONTROL) && cpu_mem_wdata[0];
    wire thermal_start_command = cpu_mmio_select && cpu_mem_we &&
                                 (cpu_mem_addr == MMIO_THERMAL_CONTROL) &&
                                 cpu_mem_wdata[0];

    wire npu_start_ready;
    wire npu_start_valid = mmio_start_command && npu_start_ready;
    wire [31:0] activation_base_reg;
    wire [31:0] weight_base_reg;
    wire [31:0] npu_activation_base = activation_base_reg;
    wire [31:0] npu_weight_base = weight_base_reg;

    assign cpu_mem_ready = cpu_mmio_select ?
                           ((mmio_start_command) ? npu_start_ready :
                            (thermal_start_command ? !thermal_busy : 1'b1)) :
                           cpu_ram_ready;
    assign cpu_mem_rdata = cpu_mmio_select ? mmio_read_data : cpu_ram_rdata;

    // The default boot addresses place two 12-PE FP4 matrices in separate
    // regions of the 256x16 RAM: [0x40,0x9F) and [0xA0,0xFF).
    reg [31:0] activation_base;
    reg [31:0] weight_base;
    reg [3:0] selected_pe;
    reg sticky_done;
    reg sticky_error;
    reg last_event_valid;
    reg [3:0] last_event_node;
    reg [3:0] last_event_state;

    assign activation_base_reg = activation_base;
    assign weight_base_reg = weight_base;

    wire [PE_COUNT-1:0] npu_result_valid;
    wire [PE_COUNT-1:0] npu_result_ready = {PE_COUNT{1'b1}};
    wire [16*PE_COUNT-1:0] npu_accum;
    wire [4*PE_COUNT-1:0] npu_fp4;
    wire [PE_COUNT-1:0] npu_overflow;
    wire [PE_COUNT-1:0] npu_inexact;
    wire [PE_COUNT-1:0] npu_underflow;
    wire npu_control_valid;
    wire [3:0] npu_control_node;
    wire [3:0] npu_control_state;
    wire npu_done_valid;
    wire npu_done_error;
    wire npu_busy;

    reg [16*PE_COUNT-1:0] result_accum;
    reg [4*PE_COUNT-1:0] result_fp4;
    reg [3*PE_COUNT-1:0] result_flags;
    reg [PE_COUNT-1:0] result_seen;

    assign debug_npu_busy = npu_busy;
    assign debug_npu_fp4_results = result_fp4;
    assign debug_npu_accumulators = result_accum;
    assign debug_npu_flags = result_flags;

    wire [15:0] mmio_read_data;

    // CPU-programmable resident thermal peripheral. Twelve signed Q2 bytes
    // are loaded through an auto-incrementing indexed data window.
    reg [95:0] thermal_initial_state_q2;
    reg [3:0] thermal_index;
    reg [5:0] thermal_step_count_reg;
    wire [5:0] thermal_step_count_input =
        thermal_start_command ? cpu_mem_wdata[6:1] : thermal_step_count_reg;
    wire thermal_start = thermal_start_command && cpu_mem_ready;
    wire thermal_busy, thermal_done, thermal_error;
    wire thermal_step_event_valid;
    wire [5:0] thermal_steps_completed;
    wire [95:0] thermal_result_q2;
    wire [11:0] thermal_cell_done_mask;
    wire thermal_active_bank_debug;

    assign debug_thermal_busy = thermal_busy;
    assign debug_thermal_done = thermal_done;
    assign debug_thermal_error = thermal_error;
    assign debug_thermal_steps_completed = thermal_steps_completed;
    assign debug_thermal_result_q2 = thermal_result_q2;

    matrixflow_thermal_resident_feedback thermal_resident (
        .clk(clk), .rst_n(!reset), .start(thermal_start),
        .initial_state_q2(thermal_initial_state_q2),
        .step_count(thermal_step_count_input),
        .busy(thermal_busy), .done(thermal_done), .error(thermal_error),
        .step_event_valid(thermal_step_event_valid),
        .step_event_ready(1'b1),
        .steps_completed(thermal_steps_completed),
        .result_state_q2(thermal_result_q2),
        .cell_done_mask(thermal_cell_done_mask),
        .active_bank_debug(thermal_active_bank_debug)
    );
    wire [3:0] safe_selected_pe =
        (selected_pe < PE_COUNT) ? selected_pe : 4'd0;
    wire selected_result_valid = result_seen[safe_selected_pe];
    wire selected_overflow = result_flags[3*safe_selected_pe + 2];
    wire selected_inexact = result_flags[3*safe_selected_pe + 1];
    wire selected_underflow = result_flags[3*safe_selected_pe + 0];
    wire [3:0] selected_fp4 = result_fp4[4*safe_selected_pe +: 4];
    wire [15:0] selected_accum = result_accum[16*safe_selected_pe +: 16];

    assign mmio_read_data =
        (cpu_mem_addr == MMIO_CONTROL) ?
            {10'b0, sticky_error, debug_npu_results_valid,
             sticky_done, npu_busy, npu_start_ready, 1'b0} :
        (cpu_mem_addr == MMIO_ACT_BASE) ?
            activation_base[15:0] :
        (cpu_mem_addr == MMIO_WEIGHT_BASE) ?
            weight_base[15:0] :
        (cpu_mem_addr == MMIO_PE_SELECT) ?
            {12'b0, selected_pe} :
        (cpu_mem_addr == MMIO_RESULT) ?
            {8'b0, selected_underflow, selected_inexact,
             selected_overflow, selected_result_valid, selected_fp4} :
        (cpu_mem_addr == MMIO_ACCUM) ?
            selected_accum :
        (cpu_mem_addr == MMIO_EVENT) ?
            {7'b0, last_event_valid, last_event_node[3:0], last_event_state} :
        (cpu_mem_addr == MMIO_THERMAL_CONTROL) ?
            {10'b0, thermal_error, 1'b0, thermal_done, thermal_busy, 2'b0} :
        (cpu_mem_addr == MMIO_THERMAL_INDEX) ?
            {12'b0, thermal_index} :
        (cpu_mem_addr == MMIO_THERMAL_DATA) ?
            {8'b0, thermal_result_q2[8*thermal_index +: 8]} :
        (cpu_mem_addr == MMIO_THERMAL_STATUS) ?
            {8'b0, thermal_step_event_valid, 1'b0, thermal_steps_completed} :
            16'h0000;

    // Existing CPU bus controller continues to serialize instruction fetch
    // and data traffic. Only its single resulting RAM request enters this
    // system-level arbiter.
    von_neumann_cpu16 #(
        .RF_LAYOUT(RF_LAYOUT),
        .ALU_LAYOUT(ALU_LAYOUT),
        .PIPELINED_FETCH(0),
        .EXTERNAL_MEMORY(1),
        .STACK_TOP(8'hDF),
        .STACK_BOTTOM(8'hC0)
    ) cpu (
        .clk(clk), .reset(reset),
        .debug_pc(debug_pc), .debug_halted(debug_cpu_halted),
        .debug_registers(debug_cpu_registers), .debug_zero_flag(),
        .debug_stack_pointer(debug_stack_pointer),
        .debug_stack_fault(debug_stack_fault), .debug_fault(debug_cpu_fault),
        .external_memory_address(cpu_mem_addr),
        .external_memory_write_data(cpu_mem_wdata),
        .external_memory_write_enable(cpu_mem_we),
        .external_memory_access_kind(cpu_mem_kind),
        .external_memory_valid(cpu_mem_valid),
        .external_memory_ready(cpu_mem_ready),
        .external_memory_read_data(cpu_mem_rdata)
    );

    wire npu_ram_valid;
    wire npu_ram_ready;
    wire [7:0] npu_ram_addr;
    wire [15:0] npu_ram_rdata;

    matrixflow_fp4_lattice_memory16 #(
        .GRID_W(GRID_W), .GRID_H(GRID_H), .PE_COUNT(PE_COUNT),
        .PE_ID_WIDTH((PE_COUNT <= 2) ? 1 : $clog2(PE_COUNT)),
        .NODE_ID_WIDTH((PE_COUNT + 1 <= 2) ? 1 : $clog2(PE_COUNT + 1))
    ) npu (
        .clk(clk), .rst_n(!reset),
        .start_valid(npu_start_valid), .start_ready(npu_start_ready),
        .activation_base(npu_activation_base),
        .weight_base(npu_weight_base),
        .ram_req_valid(npu_ram_valid), .ram_req_ready(npu_ram_ready),
        .ram_req_addr(npu_ram_addr), .ram_read_data(npu_ram_rdata),
        .result_valid(npu_result_valid), .result_ready(npu_result_ready),
        .accum_q2(npu_accum), .fp4_result(npu_fp4),
        .overflow(npu_overflow), .inexact(npu_inexact),
        .underflow(npu_underflow),
        .control_valid(npu_control_valid), .control_ready(1'b1),
        .control_node(npu_control_node), .control_state(npu_control_state),
        .done_valid(npu_done_valid), .done_ready(1'b1),
        .done_error(npu_done_error), .busy(npu_busy)
    );

    wire ram_valid;
    wire ram_access_kind;
    wire ram_write_enable;
    wire [7:0] ram_address;
    wire [15:0] ram_write_data;
    wire ram_ready;
    wire [15:0] ram_read_data;

    matrixflow_cpu_npu_ram_arbiter shared_arbiter (
        .clk(clk), .reset(reset),
        .cpu_valid(cpu_ram_valid), .cpu_access_kind(cpu_mem_kind),
        .cpu_write_enable(cpu_mem_we), .cpu_address(cpu_mem_addr),
        .cpu_write_data(cpu_mem_wdata), .cpu_ready(cpu_ram_ready),
        .cpu_read_data(cpu_ram_rdata),
        .npu_valid(npu_ram_valid), .npu_address(npu_ram_addr),
        .npu_ready(npu_ram_ready), .npu_read_data(npu_ram_rdata),
        .ram_valid(ram_valid), .ram_access_kind(ram_access_kind),
        .ram_write_enable(ram_write_enable), .ram_address(ram_address),
        .ram_write_data(ram_write_data), .ram_ready(ram_ready),
        .ram_read_data(ram_read_data)
    );

    // Shared unified 256 x 16-bit RAM. MMIO accesses are decoded before this
    // point, so addresses E0-E7 are never consumed as RAM data transactions.
    von_neumann_shared_memory256x16 #(
        .WAIT_CYCLES(RAM_WAIT_CYCLES)
    ) shared_memory (
        .clk(clk), .reset(reset),
        .valid(ram_valid && !reset),
        .access_kind(ram_access_kind), .write_enable(ram_write_enable),
        .address(ram_address), .write_data(ram_write_data),
        .read_data(ram_read_data), .ready(ram_ready)
    );

    integer i;
    always @(posedge clk or posedge reset) begin
        if (reset) begin
            activation_base <= 32'h00000040;
            weight_base <= 32'h000000A0;
            selected_pe <= 4'd0;
            sticky_done <= 1'b0;
            sticky_error <= 1'b0;
            debug_npu_done <= 1'b0;
            debug_npu_error <= 1'b0;
            debug_npu_results_valid <= 1'b0;
            debug_npu_event_valid <= 1'b0;
            last_event_valid <= 1'b0;
            last_event_node <= 4'b0;
            last_event_state <= 4'b0;
            result_accum <= {(16*PE_COUNT){1'b0}};
            result_fp4 <= {(4*PE_COUNT){1'b0}};
            result_flags <= {(3*PE_COUNT){1'b0}};
            result_seen <= {PE_COUNT{1'b0}};
            thermal_initial_state_q2 <= 96'd0;
            thermal_index <= 4'd0;
            thermal_step_count_reg <= 6'd1;
        end else begin
            if (cpu_mmio_select && cpu_mem_ready && cpu_mem_we) begin
                case (cpu_mem_addr)
                    MMIO_ACT_BASE: activation_base <= {16'b0, cpu_mem_wdata};
                    MMIO_WEIGHT_BASE: weight_base <= {16'b0, cpu_mem_wdata};
                    MMIO_PE_SELECT:
                        selected_pe <= (cpu_mem_wdata[3:0] < PE_COUNT) ?
                                       cpu_mem_wdata[3:0] : 4'd0;
                    MMIO_CONTROL: begin
                        if (cpu_mem_wdata[0] && npu_start_ready) begin
                            sticky_done <= 1'b0;
                            sticky_error <= 1'b0;
                            debug_npu_done <= 1'b0;
                            debug_npu_error <= 1'b0;
                            debug_npu_results_valid <= 1'b0;
                            result_seen <= {PE_COUNT{1'b0}};
                        end
                    end
                    MMIO_THERMAL_CONTROL: begin
                        if (cpu_mem_wdata[0] && !thermal_busy)
                            thermal_step_count_reg <= cpu_mem_wdata[6:1];
                    end
                    MMIO_THERMAL_INDEX:
                        thermal_index <= (cpu_mem_wdata[3:0] < 12) ?
                                         cpu_mem_wdata[3:0] : 4'd0;
                    MMIO_THERMAL_DATA: begin
                        if (thermal_index < 12) begin
                            thermal_initial_state_q2[8*thermal_index +: 8] <=
                                cpu_mem_wdata[7:0];
                            thermal_index <= (thermal_index == 4'd11) ? 4'd0 : thermal_index + 1'b1;
                        end
                    end
                    default: begin end
                endcase
            end

            if (cpu_mmio_select && cpu_mem_ready && !cpu_mem_we &&
                (cpu_mem_addr == MMIO_THERMAL_DATA) && (thermal_index < 12))
                thermal_index <= (thermal_index == 4'd11) ? 4'd0 : thermal_index + 1'b1;

            if (npu_result_valid != {PE_COUNT{1'b0}}) begin
                for (i=0;i<PE_COUNT;i=i+1) begin
                    if (npu_result_valid[i]) begin
                        result_accum[16*i +: 16] <= npu_accum[16*i +: 16];
                        result_fp4[4*i +: 4] <= npu_fp4[4*i +: 4];
                        result_flags[3*i +: 3] <=
                            {npu_overflow[i],npu_inexact[i],npu_underflow[i]};
                        result_seen[i] <= 1'b1;
                    end
                end
                if (&(result_seen | npu_result_valid))
                    debug_npu_results_valid <= 1'b1;
            end

            if (npu_control_valid) begin
                last_event_valid <= 1'b1;
                last_event_node <= npu_control_node;
                last_event_state <= npu_control_state;
                debug_npu_event_valid <= 1'b1;
            end

            if (npu_done_valid) begin
                sticky_done <= 1'b1;
                sticky_error <= npu_done_error;
                debug_npu_done <= 1'b1;
                debug_npu_error <= npu_done_error;
            end
        end
    end
endmodule
