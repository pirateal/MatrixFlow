// Two-client round-robin arbiter for the single shared von Neumann memory port.
// Client 0 is instruction fetch (read-only); client 1 is data access (read/write).
// A client must hold valid and its request payload until its ready is asserted.
// At most one client is accepted per cycle. Reset gives fetch the first tie-break.
module von_neumann_memory_arbiter (
    input wire clk,
    input wire reset,

    input wire fetch_valid,
    input wire [7:0] fetch_address,
    output wire fetch_ready,
    output wire [15:0] fetch_read_data,

    input wire data_valid,
    input wire data_write_enable,
    input wire [7:0] data_address,
    input wire [15:0] data_write_data,
    output wire data_ready,
    output wire [15:0] data_read_data,

    output wire [7:0] memory_address,
    output wire [15:0] memory_write_data,
    output wire memory_write_enable,
    output wire memory_access_kind,
    output wire memory_valid,
    input wire memory_ready,
    input wire [15:0] memory_read_data
);
    reg prefer_data;
    wire grant_fetch;
    wire grant_data;

    // Round-robin arbitration. A lone requester is always serviced.
    assign grant_fetch = fetch_valid &&
                         (!data_valid || !prefer_data);
    assign grant_data = data_valid &&
                        (!fetch_valid || prefer_data);

    assign memory_valid = grant_fetch || grant_data;
    assign memory_access_kind = grant_data;
    assign memory_write_enable = grant_data && data_write_enable;
    assign memory_address = grant_data ? data_address : fetch_address;
    assign memory_write_data = data_write_data;

    assign fetch_ready = grant_fetch && memory_ready;
    assign data_ready = grant_data && memory_ready;

    // Read data is broadcast; only the granted client may consume it.
    assign fetch_read_data = memory_read_data;
    assign data_read_data = memory_read_data;

    // After each accepted request, prefer the other client on the next tie.
    always @(posedge clk) begin
      if (reset)
        prefer_data <= 1'b0;
      else if (memory_valid && memory_ready)
        prefer_data <= grant_fetch;
    end
endmodule
