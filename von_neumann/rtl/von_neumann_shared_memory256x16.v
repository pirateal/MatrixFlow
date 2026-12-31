// Unified 256 x 16-bit stored-program memory.
// One shared request channel serves instruction fetches and data accesses.
// access_kind=0: instruction fetch (read-only); access_kind=1: data access.
// Data writes commit on rising edge; reads are asynchronous.
//
// WAIT_CYCLES=0 preserves the original zero-wait interface and does not
// depend on the optional reset pin. WAIT_CYCLES>0 inserts deterministic
// ready/valid wait states; that mode uses reset to clear the wait controller.
module von_neumann_shared_memory256x16 #(
    parameter integer WAIT_CYCLES = 0
) (
    input wire clk,
    input wire valid,
    input wire access_kind,
    input wire write_enable,
    input wire [7:0] address,
    input wire [15:0] write_data,
    output wire [15:0] read_data,
    output wire ready,
    // Appended to preserve the original positional port order.
    input wire reset
);
    reg [15:0] mem [0:255];

    reg wait_active;
    reg [31:0] wait_counter;

    assign read_data = mem[address];

    generate
        if (WAIT_CYCLES == 0) begin : zero_wait
            assign ready = valid;
            always @(posedge clk) begin
                if (valid && ready && access_kind && write_enable)
                    mem[address] <= write_data;
            end
        end else begin : wait_state
            assign ready = valid && wait_active && (wait_counter == 0);
            always @(posedge clk) begin
                if (reset) begin
                    wait_active <= 1'b0;
                    wait_counter <= 32'd0;
                end else if (!valid) begin
                    wait_active <= 1'b0;
                    wait_counter <= 32'd0;
                end else if (!wait_active) begin
                    wait_active <= 1'b1;
                    wait_counter <= WAIT_CYCLES - 1;
                end else if (wait_counter != 0) begin
                    wait_counter <= wait_counter - 1'b1;
                end else if (valid && ready) begin
                    wait_active <= 1'b0;
                    wait_counter <= 32'd0;
                end
            end
            always @(posedge clk) begin
                if (valid && ready && access_kind && write_enable && !reset)
                    mem[address] <= write_data;
            end
        end
    endgenerate
endmodule
