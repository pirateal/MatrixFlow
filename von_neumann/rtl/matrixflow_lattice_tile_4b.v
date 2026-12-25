// MatrixFlow 2x2-plus-parent event-driven lattice tile.
// Four-bit values are symbolic bit-set states (0..15), NOT IEEE FP4.
module matrixflow_lattice_tile_4b (
    input  wire       clk,
    input  wire       rst_n,

    input  wire       in_valid,
    output wire       in_ready,
    input  wire [2:0] in_node,
    input  wire [3:0] in_value,

    output wire       out_valid,
    input  wire       out_ready,
    output wire [2:0] out_node,
    output wire [3:0] out_value,

    output wire       busy,
    output wire [4:0] work_pending_debug,
    output wire [4:0] notify_pending_debug,
    output wire [19:0] state_debug,
    output reg  [15:0] work_updates
);

    // Node IDs:
    //   0 1
    //   2 3     4 = coarse parent
    // Fine nodes connect laterally and to node 4. Node 4 feeds all
    // four fine nodes, creating an explicit coarse/fine feedback loop.
    reg [3:0] cell_state [0:4];
    reg [3:0] cell_drive [0:4];

    // One pending bit per node gives duplicate suppression without a
    // dynamically sized queue. New events are coalesced by node.
    reg [4:0] work_pending;
    reg [4:0] notify_pending;
    reg [4:0] notify_dirty;
    reg [3:0] notify_payload [0:4];

    // Lock the selected output while the receiver applies back-pressure.
    reg       out_lock_valid;
    reg [2:0] out_lock_node;

    reg       have_work;
    reg [2:0] work_node;
    reg [4:0] links;
    reg [3:0] neighbour_mix;
    reg [3:0] lookup_index;
    reg [3:0] candidate;
    reg [3:0] next_state;
    reg       state_changed;

    reg       have_notify;
    reg [2:0] selected_notify_node;

    integer work_scan_index;
    integer notify_scan_index;
    integer mix_index;
    integer reset_index;

    function [3:0] nonlinear_sbox;
        input [3:0] value;
        begin
            // PRESENT 4-bit substitution permutation, used here only as
            // a deterministic nonlinear lookup (not as a cipher).
            case (value)
                4'h0: nonlinear_sbox = 4'hC;
                4'h1: nonlinear_sbox = 4'h5;
                4'h2: nonlinear_sbox = 4'h6;
                4'h3: nonlinear_sbox = 4'hB;
                4'h4: nonlinear_sbox = 4'h9;
                4'h5: nonlinear_sbox = 4'h0;
                4'h6: nonlinear_sbox = 4'hA;
                4'h7: nonlinear_sbox = 4'hD;
                4'h8: nonlinear_sbox = 4'h3;
                4'h9: nonlinear_sbox = 4'hE;
                4'hA: nonlinear_sbox = 4'hF;
                4'hB: nonlinear_sbox = 4'h8;
                4'hC: nonlinear_sbox = 4'h4;
                4'hD: nonlinear_sbox = 4'h7;
                4'hE: nonlinear_sbox = 4'h1;
                4'hF: nonlinear_sbox = 4'h2;
                default: nonlinear_sbox = 4'h0;
            endcase
        end
    endfunction

    function [4:0] node_links;
        input [2:0] node;
        begin
            case (node)
                3'd0: node_links = 5'b10110; // 1, 2, parent
                3'd1: node_links = 5'b11001; // 0, 3, parent
                3'd2: node_links = 5'b11001; // 0, 3, parent
                3'd3: node_links = 5'b10110; // 1, 2, parent
                3'd4: node_links = 5'b01111; // all four fine cells
                default: node_links = 5'b00000;
            endcase
        end
    endfunction

    assign busy = |work_pending;
    assign in_ready = rst_n && (work_pending == 5'b00000) && (in_node < 3'd5);
    assign out_valid = |notify_pending;

    assign work_pending_debug = work_pending;
    assign notify_pending_debug = notify_pending;
    assign state_debug = {
        cell_state[4], cell_state[3], cell_state[2],
        cell_state[1], cell_state[0]
    };

    // Select the lowest pending work ID for deterministic scheduling.
    always @* begin
        have_work = 1'b0;
        work_node = 3'd0;
        for (work_scan_index = 0; work_scan_index < 5; work_scan_index = work_scan_index + 1) begin
            if (!have_work && work_pending[work_scan_index]) begin
                have_work = 1'b1;
                work_node = work_scan_index[2:0];
            end
        end

        links = node_links(work_node);
        neighbour_mix = 4'h0;
        for (mix_index = 0; mix_index < 5; mix_index = mix_index + 1) begin
            if (links[mix_index])
                neighbour_mix = neighbour_mix ^ cell_state[mix_index];
        end

        // Local state + injected drive + XOR-combined neighbour state
        // enter a nonlinear 4-bit lookup. OR makes the first-version
        // state transition monotonic and guarantees finite convergence.
        lookup_index = cell_drive[work_node] ^ neighbour_mix ^ {1'b0, work_node};
        candidate = nonlinear_sbox(lookup_index);
        next_state = cell_state[work_node] | candidate;
        state_changed = have_work && (next_state != cell_state[work_node]);
    end

    // Hold the first selected notification stable until it is accepted.
    // While it is locked, later node notifications cannot change its ID.
    always @* begin
        have_notify = 1'b0;
        selected_notify_node = 3'd0;
        if (out_lock_valid) begin
            selected_notify_node = out_lock_node;
            have_notify = notify_pending[out_lock_node];
        end else begin
            for (notify_scan_index = 0; notify_scan_index < 5; notify_scan_index = notify_scan_index + 1) begin
                if (!have_notify && notify_pending[notify_scan_index]) begin
                    have_notify = 1'b1;
                    selected_notify_node = notify_scan_index[2:0];
                end
            end
        end
    end

    assign out_node = selected_notify_node;
    assign out_value = notify_payload[selected_notify_node];

    always @(posedge clk) begin
        if (!rst_n) begin
            work_pending <= 5'b00000;
            notify_pending <= 5'b00000;
            notify_dirty <= 5'b00000;
            out_lock_valid <= 1'b0;
            out_lock_node <= 3'd0;
            work_updates <= 16'd0;
            for (reset_index = 0; reset_index < 5; reset_index = reset_index + 1) begin
                cell_state[reset_index] <= 4'h0;
                cell_drive[reset_index] <= 4'h0;
                notify_payload[reset_index] <= 4'h0;
            end
        end else begin
            // External event injection is accepted only when the internal
            // work mask is empty. Notification draining may continue in
            // parallel because payloads are separately buffered.
            if (in_valid && in_ready) begin
                cell_drive[in_node] <= in_value;
                work_pending[in_node] <= 1'b1;
            end

            if (have_work) begin
                work_pending <=
                    (work_pending & ~(5'b00001 << work_node)) |
                    (state_changed ? links : 5'b00000);
                cell_drive[work_node] <= 4'h0;
                work_updates <= work_updates + 16'd1;
                if (state_changed)
                    cell_state[work_node] <= next_state;
            end

            // A pending notification carries a snapshot. If the same cell
            // changes again while that snapshot is stalled/queued, mark it
            // dirty and send one refreshed snapshot after the old one acks.
            if (out_valid && out_ready) begin
                if (notify_dirty[selected_notify_node]) begin
                    notify_dirty[selected_notify_node] <= 1'b0;
                    notify_payload[selected_notify_node] <= cell_state[selected_notify_node];
                end else begin
                    notify_pending[selected_notify_node] <= 1'b0;
                    notify_dirty[selected_notify_node] <= 1'b0;
                end
            end

            if (state_changed) begin
                if ((out_valid && out_ready) &&
                    (selected_notify_node == work_node)) begin
                    // The old snapshot was accepted on this edge; queue the
                    // just-computed state as the next notification.
                    notify_pending[work_node] <= 1'b1;
                    notify_dirty[work_node] <= 1'b0;
                    notify_payload[work_node] <= next_state;
                end else if (notify_pending[work_node]) begin
                    notify_dirty[work_node] <= 1'b1;
                end else begin
                    notify_pending[work_node] <= 1'b1;
                    notify_dirty[work_node] <= 1'b0;
                    notify_payload[work_node] <= next_state;
                end
            end

            if (!out_lock_valid && out_valid && !out_ready) begin
                out_lock_valid <= 1'b1;
                out_lock_node <= selected_notify_node;
            end else if (out_lock_valid && out_valid && out_ready) begin
                out_lock_valid <= 1'b0;
            end
        end
    end

endmodule
