// Unified 256 x 16-bit stored-program memory.
// One shared request channel serves instruction fetches and data accesses.
// access_kind=0: instruction fetch (read-only); access_kind=1: data access.
// Data writes commit on rising edge; reads are asynchronous, zero-wait.
module von_neumann_shared_memory256x16 (
    input wire clk,
    input wire valid,
    input wire access_kind,
    input wire write_enable,
    input wire [7:0] address,
    input wire [15:0] write_data,
    output wire [15:0] read_data,
    output wire ready
);
    reg [15:0] mem [0:255];

    assign ready = valid;
    assign read_data = mem[address];

    always @(posedge clk) begin
      if (valid && access_kind && write_enable)
        mem[address] <= write_data;
    end
endmodule
