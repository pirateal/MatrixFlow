module matrixflow_sram_completion_guard #(
    parameter integer REF_CLK_MHZ = 100,
    parameter integer READ_ACCESS_NS = 10,
    parameter integer WRITE_CYCLE_NS = 10,
    parameter integer GUARD_NS = 10
) (
    input  wire ref_clk,
    input  wire reset_n,
    input  wire request_active_async,
    input  wire write_active_async,
    output wire cycle_done
);
    localparam integer READ_TOTAL_NS = READ_ACCESS_NS + GUARD_NS;
    localparam integer WRITE_TOTAL_NS = WRITE_CYCLE_NS + GUARD_NS;

    localparam integer READ_WAIT_RAW =
        ((READ_TOTAL_NS * REF_CLK_MHZ) + 999) / 1000;
    localparam integer WRITE_WAIT_RAW =
        ((WRITE_TOTAL_NS * REF_CLK_MHZ) + 999) / 1000;

    localparam integer READ_WAIT_CYCLES =
        (READ_WAIT_RAW < 1) ? 1 : READ_WAIT_RAW;
    localparam integer WRITE_WAIT_CYCLES =
        (WRITE_WAIT_RAW < 1) ? 1 : WRITE_WAIT_RAW;

    // Sticky asynchronous request catcher.
    //
    // A plain toggle synchronizer can lose two closely spaced CE# requests
    // when the event toggles twice before the reference clock samples it.
    // This set/clear event flag retains a request until the local clock domain
    // acknowledges capture. The source is allowed to issue another request
    // only after the prior SRAM transaction has completed and CE# has returned
    // inactive, which is the MatrixFlow four-phase protocol.
    reg request_pending;
    reg clear_pending;
    always @(posedge request_active_async or posedge clear_pending or negedge reset_n) begin
        if (!reset_n)
            request_pending <= 1'b0;
        else if (clear_pending)
            request_pending <= 1'b0;
        else
            request_pending <= 1'b1;
    end

    reg write_meta, write_sync;
    reg busy;
    reg mode_capture;
    reg write_latched;
    reg done_latched;
    reg [31:0] elapsed_cycles;

    wire timing_complete = busy && !mode_capture &&
        (write_latched ? (elapsed_cycles >= WRITE_WAIT_CYCLES-1)
                       : (elapsed_cycles >= READ_WAIT_CYCLES-1));

    // Completion is an asynchronous four-phase output: it is asserted only
    // after the timed interval, and cleared immediately when CE# is released.
    // Clearing done_latched on the inactive edge prevents a stale completion
    // from acknowledging the next CE# request before its new event is timed.
    always @(posedge ref_clk or negedge reset_n or negedge request_active_async) begin
        if (!reset_n || !request_active_async)
            done_latched <= 1'b0;
        else if (timing_complete)
            done_latched <= 1'b1;
    end

    always @(posedge ref_clk or negedge reset_n) begin
        if (!reset_n) begin
            write_meta      <= 1'b0;
            write_sync      <= 1'b0;
            clear_pending   <= 1'b0;
            busy            <= 1'b0;
            mode_capture    <= 1'b0;
            write_latched   <= 1'b0;
            elapsed_cycles  <= 32'd0;
        end else begin
            write_meta <= write_active_async;
            write_sync <= write_meta;
            clear_pending <= 1'b0;

            if (!busy && request_pending) begin
                // Consume the retained event only after it has crossed into
                // the reference-clock domain. The asynchronous clear pulse
                // acknowledges that capture back to the event catcher.
                clear_pending  <= 1'b1;
                busy           <= 1'b1;
                mode_capture   <= 1'b1;
                elapsed_cycles <= 32'd0;
            end else if (busy && mode_capture) begin
                // Allow the write-mode synchronizer two stages to settle
                // before choosing the appropriate read/write wait budget.
                write_latched <= write_sync;
                mode_capture <= 1'b0;
                elapsed_cycles <= 32'd0;
            end else if (busy) begin
                if (timing_complete) begin
                    busy <= 1'b0;
                end else begin
                    elapsed_cycles <= elapsed_cycles + 1'b1;
                end
            end
        end
    end

    // Suppress completion from the previous cycle as soon as a new
    // asynchronous request is captured; the local state machine must consume
    // and time the new event before completion can reassert.
    assign cycle_done = request_active_async & done_latched & ~request_pending;
endmodule
