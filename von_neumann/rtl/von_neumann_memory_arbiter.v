// Two-client round-robin arbiter for the single shared von Neumann memory port.
// Client 0 is instruction fetch (read-only); client 1 is data access (read/write).
// A client must hold valid and its request payload until its ready is asserted.
// At most one client is accepted per cycle. Reset gives fetch the first tie-break.
module von_neumann_memory_arbiter #(
    // Set only when the upstream controller guarantees the two request
    // channels are mutually exclusive. The default retains round-robin policy.
    parameter EXCLUSIVE_REQUESTS = 0,
    // ADDRESS_LAYOUT=1 is valid only with exclusive request mode.
    parameter ADDRESS_LAYOUT = 0
) (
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
    wire grant_fetch;
    wire grant_data;

    generate
        if (EXCLUSIVE_REQUESTS != 0) begin : exclusive_request_mode
            // The CPU state machine issues no more than one request at once.
            // Remove the round-robin priority mux from this constrained use.
            assign grant_fetch = fetch_valid;
            assign grant_data = data_valid;
        end else begin : round_robin_request_mode
            reg prefer_data;
            // General two-client round-robin arbitration. A lone requester
            // is always serviced; simultaneous requests alternate priority.
            assign grant_fetch = fetch_valid &&
                                 (!data_valid || !prefer_data);
            assign grant_data = data_valid &&
                                (!fetch_valid || prefer_data);

            always @(posedge clk) begin
                if (reset)
                    prefer_data <= 1'b0;
                else if (memory_valid && memory_ready)
                    prefer_data <= grant_fetch;
            end
        end
    endgenerate

    assign memory_valid = grant_fetch || grant_data;
    assign memory_access_kind = grant_data;
    assign memory_write_enable = grant_data && data_write_enable;
    generate
        if ((EXCLUSIVE_REQUESTS != 0) && (ADDRESS_LAYOUT != 0)) begin : exclusive_onehot_address
            // The exclusive CPU mode guarantees at most one grant. A masked
            // OR implements the two-source address selection without a mux.
            assign memory_address =
                (fetch_address & {8{grant_fetch}}) |
                (data_address & {8{grant_data}});
        end else begin : mux_address
            // Preserve priority-mux behavior for the general round-robin mode.
            assign memory_address = grant_data ? data_address : fetch_address;
        end
    endgenerate
    assign memory_write_data = data_write_data;

    assign fetch_ready = grant_fetch && memory_ready;
    assign data_ready = grant_data && memory_ready;

    // Read data is broadcast; only the granted client may consume it.
    assign fetch_read_data = memory_read_data;
    assign data_read_data = memory_read_data;

endmodule
