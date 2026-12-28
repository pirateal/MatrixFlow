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

    // Each rising edge of the asynchronous active request marks a new SRAM
    // cycle. Toggle synchronisation preserves the event even when CE# is only
    // briefly inactive between completed four-phase transactions.
    reg request_toggle;
    always @(posedge request_active_async or negedge reset_n) begin
        if (!reset_n)
            request_toggle <= 1'b0;
        else
            request_toggle <= ~request_toggle;
    end

    reg event_meta, event_sync;
    reg write_meta, write_sync;
    reg event_seen;
    reg busy;
    reg write_latched;
    reg done_latched;
    reg [31:0] elapsed_cycles;

    always @(posedge ref_clk or negedge reset_n) begin
        if (!reset_n) begin
            event_meta      <= 1'b0;
            event_sync      <= 1'b0;
            write_meta      <= 1'b0;
            write_sync      <= 1'b0;
            event_seen      <= 1'b0;
            busy            <= 1'b0;
            write_latched   <= 1'b0;
            done_latched    <= 1'b0;
            elapsed_cycles  <= 32'd0;
        end else begin
            event_meta <= request_toggle;
            event_sync <= event_meta;
            write_meta <= write_active_async;
            write_sync <= write_meta;

            if (event_sync != event_seen) begin
                event_seen     <= event_sync;
                busy           <= 1'b1;
                write_latched  <= write_sync;
                done_latched   <= 1'b0;
                elapsed_cycles <= 32'd0;
            end else if (busy && !done_latched) begin
                if (write_latched) begin
                    if (elapsed_cycles >= WRITE_WAIT_CYCLES-1) begin
                        done_latched <= 1'b1;
                        busy <= 1'b0;
                    end else begin
                        elapsed_cycles <= elapsed_cycles + 1'b1;
                    end
                end else begin
                    if (elapsed_cycles >= READ_WAIT_CYCLES-1) begin
                        done_latched <= 1'b1;
                        busy <= 1'b0;
                    end else begin
                        elapsed_cycles <= elapsed_cycles + 1'b1;
                    end
                end
            end
        end
    end

    // Gate completion with the raw active level and the event synchroniser.
    // A new request suppresses stale completion immediately, before it has
    // propagated through the reference-clock synchroniser.
    assign cycle_done = request_active_async &
                        done_latched &
                        (request_toggle == event_seen);
endmodule
