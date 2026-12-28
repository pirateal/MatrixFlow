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

    // CE# inactive asynchronously asserts the local timing-controller reset.
    // When a new SRAM request becomes active, reset release is synchronised
    // through two reference-clock stages. A short CE# high interval therefore
    // resets/re-arms the controller even if the local clock never samples it.
    // The main controller sees only the synchronised release signal, avoiding
    // multiple asynchronous event controls on a single state element.
    wire guard_reset_n = reset_n & request_active_async;
    reg request_release_meta;
    reg request_release_sync;

    always @(posedge ref_clk or negedge guard_reset_n) begin
        if (!guard_reset_n) begin
            request_release_meta <= 1'b0;
            request_release_sync <= 1'b0;
        end else begin
            request_release_meta <= 1'b1;
            request_release_sync <= request_release_meta;
        end
    end

    reg write_meta, write_sync;
    reg armed;
    reg busy;
    reg mode_capture;
    reg write_latched;
    reg done_latched;
    reg [31:0] elapsed_cycles;

    wire timing_complete = busy && !mode_capture &&
        (write_latched ? (elapsed_cycles >= WRITE_WAIT_CYCLES-1)
                       : (elapsed_cycles >= READ_WAIT_CYCLES-1));

    // All controller state is asynchronously cleared while CE# is inactive.
    // Release is synchronous because request_release_sync is the second stage
    // of the local reset-release synchronizer.
    always @(posedge ref_clk or negedge request_release_sync) begin
        if (!request_release_sync) begin
            write_meta      <= 1'b0;
            write_sync      <= 1'b0;
            armed           <= 1'b1;
            busy            <= 1'b0;
            mode_capture    <= 1'b0;
            write_latched   <= 1'b0;
            done_latched    <= 1'b0;
            elapsed_cycles  <= 32'd0;
        end else begin
            write_meta <= write_active_async;
            write_sync <= write_meta;

            if (armed) begin
                // One timing transaction per CE# assertion.
                armed           <= 1'b0;
                busy            <= 1'b1;
                mode_capture    <= 1'b1;
                elapsed_cycles  <= 32'd0;
            end else if (busy && mode_capture) begin
                // The two-stage request-release synchronizer has already
                // allowed the WE# synchronizer to settle before this capture.
                write_latched   <= write_sync;
                mode_capture    <= 1'b0;
                elapsed_cycles  <= 32'd0;
            end else if (busy) begin
                if (timing_complete) begin
                    done_latched <= 1'b1;
                    busy <= 1'b0;
                end else begin
                    elapsed_cycles <= elapsed_cycles + 1'b1;
                end
            end
        end
    end

    // done_latched cannot be stale on a new SRAM request: it is asynchronously
    // cleared by CE# inactive and the output is held low until the two-stage
    // reset-release synchronizer and the full selected timing interval finish.
    assign cycle_done = request_active_async &
                        request_release_sync &
                        done_latched;
endmodule
