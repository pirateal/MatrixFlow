`timescale 1ns/1ps

module tb_von_neumann_cpu_bus_controller_auto_layout;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    wire [7:0] pc_base, pc_fused, pc_manual_onehot, pc_manual_nested;
    wire [15:0] ins_base, ins_fused, ins_manual_onehot, ins_manual_nested;
    wire iv_base, iv_fused, iv_manual_onehot, iv_manual_nested;
    wire h_base, h_fused, h_manual_onehot, h_manual_nested;
    wire dr_base, dr_fused, dr_manual_onehot, dr_manual_nested;
    wire [15:0] ddata_base, ddata_fused, ddata_manual_onehot, ddata_manual_nested;
    wire [7:0] ma_base, ma_fused, ma_manual_onehot, ma_manual_nested;
    wire [15:0] mw_base, mw_fused, mw_manual_onehot, mw_manual_nested;
    wire mwe_base, mak_base, mv_base;
    wire mwe_fused, mak_fused, mv_fused;
    wire mwe_manual_onehot, mak_manual_onehot, mv_manual_onehot;
    wire mwe_manual_nested, mak_manual_nested, mv_manual_nested;

    // Defaults use AUTO. Fusion-off selects nested fetch + masked-OR arbiter.
    von_neumann_cpu_bus_controller #(
        .PIPELINED_FETCH(0),
        .FETCH_ADDRESS_LAYOUT(2),
        .ARBITER_ADDRESS_LAYOUT(2)
    ) baseline_auto (
        .clk(clk), .reset(reset), .pc(pc_base), .instruction(ins_base),
        .instruction_valid(iv_base), .halted(h_base),
        .execute_done(1'b0), .execute_branch(1'b0),
        .execute_branch_target(8'h00), .execute_halt(1'b0),
        .data_valid(1'b0), .data_write_enable(1'b0),
        .data_address(8'h00), .data_write_data(16'h0000),
        .data_ready(dr_base), .data_read_data(ddata_base),
        .memory_address(ma_base), .memory_write_data(mw_base),
        .memory_write_enable(mwe_base), .memory_access_kind(mak_base),
        .memory_valid(mv_base), .memory_ready(1'b0), .memory_read_data(16'h0000)
    );

    // Fusion-on AUTO selects one-hot fetch + nested-mux arbiter.
    von_neumann_cpu_bus_controller #(
        .PIPELINED_FETCH(1),
        .FETCH_ADDRESS_LAYOUT(2),
        .ARBITER_ADDRESS_LAYOUT(2)
    ) fused_auto (
        .clk(clk), .reset(reset), .pc(pc_fused), .instruction(ins_fused),
        .instruction_valid(iv_fused), .halted(h_fused),
        .execute_done(1'b0), .execute_branch(1'b0),
        .execute_branch_target(8'h00), .execute_halt(1'b0),
        .data_valid(1'b0), .data_write_enable(1'b0),
        .data_address(8'h00), .data_write_data(16'h0000),
        .data_ready(dr_fused), .data_read_data(ddata_fused),
        .memory_address(ma_fused), .memory_write_data(mw_fused),
        .memory_write_enable(mwe_fused), .memory_access_kind(mak_fused),
        .memory_valid(mv_fused), .memory_ready(1'b0), .memory_read_data(16'h0000)
    );

    // Explicit overrides must take precedence over AUTO policy.
    von_neumann_cpu_bus_controller #(
        .PIPELINED_FETCH(1),
        .FETCH_ADDRESS_LAYOUT(1),
        .ARBITER_ADDRESS_LAYOUT(0)
    ) manual_onehot (
        .clk(clk), .reset(reset), .pc(pc_manual_onehot), .instruction(ins_manual_onehot),
        .instruction_valid(iv_manual_onehot), .halted(h_manual_onehot),
        .execute_done(1'b0), .execute_branch(1'b0),
        .execute_branch_target(8'h00), .execute_halt(1'b0),
        .data_valid(1'b0), .data_write_enable(1'b0),
        .data_address(8'h00), .data_write_data(16'h0000),
        .data_ready(dr_manual_onehot), .data_read_data(ddata_manual_onehot),
        .memory_address(ma_manual_onehot), .memory_write_data(mw_manual_onehot),
        .memory_write_enable(mwe_manual_onehot), .memory_access_kind(mak_manual_onehot),
        .memory_valid(mv_manual_onehot), .memory_ready(1'b0), .memory_read_data(16'h0000)
    );

    von_neumann_cpu_bus_controller #(
        .PIPELINED_FETCH(0),
        .FETCH_ADDRESS_LAYOUT(0),
        .ARBITER_ADDRESS_LAYOUT(0)
    ) manual_nested (
        .clk(clk), .reset(reset), .pc(pc_manual_nested), .instruction(ins_manual_nested),
        .instruction_valid(iv_manual_nested), .halted(h_manual_nested),
        .execute_done(1'b0), .execute_branch(1'b0),
        .execute_branch_target(8'h00), .execute_halt(1'b0),
        .data_valid(1'b0), .data_write_enable(1'b0),
        .data_address(8'h00), .data_write_data(16'h0000),
        .data_ready(dr_manual_nested), .data_read_data(ddata_manual_nested),
        .memory_address(ma_manual_nested), .memory_write_data(mw_manual_nested),
        .memory_write_enable(mwe_manual_nested), .memory_access_kind(mak_manual_nested),
        .memory_valid(mv_manual_nested), .memory_ready(1'b0), .memory_read_data(16'h0000)
    );

    initial begin
        #1;
        if (baseline_auto.EFFECTIVE_FETCH_ADDRESS_LAYOUT !== 0 ||
            baseline_auto.EFFECTIVE_ARBITER_ADDRESS_LAYOUT !== 1)
            $fatal(1, "fusion-off AUTO must resolve to nested-fetch/masked-OR-arbiter");
        if (fused_auto.EFFECTIVE_FETCH_ADDRESS_LAYOUT !== 1 ||
            fused_auto.EFFECTIVE_ARBITER_ADDRESS_LAYOUT !== 0)
            $fatal(1, "fusion-on AUTO must resolve to one-hot-fetch/nested-mux-arbiter");
        if (manual_onehot.EFFECTIVE_FETCH_ADDRESS_LAYOUT !== 1 ||
            manual_onehot.EFFECTIVE_ARBITER_ADDRESS_LAYOUT !== 0)
            $fatal(1, "explicit mixed layout override was not preserved");
        if (manual_nested.EFFECTIVE_FETCH_ADDRESS_LAYOUT !== 0 ||
            manual_nested.EFFECTIVE_ARBITER_ADDRESS_LAYOUT !== 0)
            $fatal(1, "explicit nested layout override was not preserved");

        $display("PASS: AUTO selects the measured joint fetch/arbiter layouts for both fusion modes; explicit overrides preserved");
        $finish;
    end
endmodule
