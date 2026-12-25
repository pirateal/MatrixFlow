// Parameterized rectangular MatrixFlow event-driven lattice with one coarse parent.
// Values are four-bit symbolic bit-set states, NOT IEEE FP4 or signed INT4.
module matrixflow_lattice_mesh_4b #(
    parameter integer GRID_W = 2,
    parameter integer GRID_H = 2
) (
    input  wire clk,
    input  wire rst_n,

    input  wire in_valid,
    output wire in_ready,
    input  wire [NODE_ID_WIDTH-1:0] in_node,
    input  wire [3:0] in_value,

    output wire out_valid,
    input  wire out_ready,
    output wire [NODE_ID_WIDTH-1:0] out_node,
    output wire [3:0] out_value,

    output wire busy,
    output wire [NODE_COUNT-1:0] work_pending_debug,
    output wire [NODE_COUNT-1:0] notify_pending_debug,
    output wire [4*NODE_COUNT-1:0] state_debug,
    output reg [15:0] work_updates
);
    localparam integer FINE_COUNT = GRID_W * GRID_H;
    localparam integer NODE_COUNT = FINE_COUNT + 1;
    localparam integer NODE_ID_WIDTH = (NODE_COUNT <= 2) ? 1 : $clog2(NODE_COUNT);

    reg [3:0] cell_state [0:NODE_COUNT-1];
    reg [3:0] cell_drive [0:NODE_COUNT-1];
    reg [NODE_COUNT-1:0] work_pending;
    reg [NODE_COUNT-1:0] notify_pending;
    reg [NODE_COUNT-1:0] notify_dirty;
    reg [3:0] notify_payload [0:NODE_COUNT-1];

    reg out_lock_valid;
    reg [NODE_ID_WIDTH-1:0] out_lock_node;

    reg have_work;
    reg [NODE_ID_WIDTH-1:0] work_node;
    reg [NODE_COUNT-1:0] links;
    reg [3:0] neighbour_mix;
    reg [3:0] node_id_nibble;
    reg [3:0] lookup_index;
    reg [3:0] candidate;
    reg [3:0] next_state;
    reg state_changed;

    reg have_notify;
    reg [NODE_ID_WIDTH-1:0] selected_notify_node;

    integer work_scan_index;
    integer notify_scan_index;
    integer mix_index;
    integer reset_index;

    function [3:0] nonlinear_sbox;
        input [3:0] value;
        begin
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

    // Cardinal neighbours plus the coarse parent for every fine cell.
    // The parent links back to every fine cell. Dimensions are rectangular;
    // no cubic or symmetric geometry is assumed.
    function [NODE_COUNT-1:0] node_links;
        input integer node;
        integer x;
        integer y;
        integer index;
        begin
            node_links = {NODE_COUNT{1'b0}};
            if (node == FINE_COUNT) begin
                for (index = 0; index < FINE_COUNT; index = index + 1)
                    node_links[index] = 1'b1;
            end else if ((node >= 0) && (node < FINE_COUNT)) begin
                x = node % GRID_W;
                y = node / GRID_W;
                if (x > 0)
                    node_links[node-1] = 1'b1;
                if (x < GRID_W-1)
                    node_links[node+1] = 1'b1;
                if (y > 0)
                    node_links[node-GRID_W] = 1'b1;
                if (y < GRID_H-1)
                    node_links[node+GRID_W] = 1'b1;
                node_links[FINE_COUNT] = 1'b1;
            end
        end
    endfunction

    assign busy = |work_pending;
    assign in_ready = rst_n && (work_pending == {NODE_COUNT{1'b0}})
                      && (in_node < NODE_COUNT);
    assign out_valid = |notify_pending;
    assign work_pending_debug = work_pending;
    assign notify_pending_debug = notify_pending;

    genvar debug_index;
    generate
        for (debug_index = 0; debug_index < NODE_COUNT; debug_index = debug_index + 1) begin : GEN_STATE_DEBUG
            assign state_debug[debug_index*4 +: 4] = cell_state[debug_index];
        end
    endgenerate

    always @* begin
        have_work = 1'b0;
        work_node = {NODE_ID_WIDTH{1'b0}};
        for (work_scan_index = 0; work_scan_index < NODE_COUNT; work_scan_index = work_scan_index + 1) begin
            if (!have_work && work_pending[work_scan_index]) begin
                have_work = 1'b1;
                work_node = work_scan_index;
            end
        end

        links = node_links(work_node);
        neighbour_mix = 4'h0;
        for (mix_index = 0; mix_index < NODE_COUNT; mix_index = mix_index + 1) begin
            if (links[mix_index])
                neighbour_mix = neighbour_mix ^ cell_state[mix_index];
        end

        node_id_nibble = work_node;
        lookup_index = cell_drive[work_node] ^ neighbour_mix ^ node_id_nibble;
        candidate = nonlinear_sbox(lookup_index);
        next_state = cell_state[work_node] | candidate;
        state_changed = have_work && (next_state != cell_state[work_node]);
    end

    always @* begin
        have_notify = 1'b0;
        selected_notify_node = {NODE_ID_WIDTH{1'b0}};
        if (out_lock_valid) begin
            selected_notify_node = out_lock_node;
            have_notify = notify_pending[out_lock_node];
        end else begin
            for (notify_scan_index = 0; notify_scan_index < NODE_COUNT; notify_scan_index = notify_scan_index + 1) begin
                if (!have_notify && notify_pending[notify_scan_index]) begin
                    have_notify = 1'b1;
                    selected_notify_node = notify_scan_index;
                end
            end
        end
    end

    assign out_node = selected_notify_node;
    assign out_value = notify_payload[selected_notify_node];

    always @(posedge clk) begin
        if (!rst_n) begin
            work_pending <= {NODE_COUNT{1'b0}};
            notify_pending <= {NODE_COUNT{1'b0}};
            notify_dirty <= {NODE_COUNT{1'b0}};
            out_lock_valid <= 1'b0;
            out_lock_node <= {NODE_ID_WIDTH{1'b0}};
            work_updates <= 16'd0;
            for (reset_index = 0; reset_index < NODE_COUNT; reset_index = reset_index + 1) begin
                cell_state[reset_index] <= 4'h0;
                cell_drive[reset_index] <= 4'h0;
                notify_payload[reset_index] <= 4'h0;
            end
        end else begin
            if (in_valid && in_ready) begin
                cell_drive[in_node] <= in_value;
                work_pending[in_node] <= 1'b1;
            end

            if (have_work) begin
                work_pending <= (work_pending & ~({{(NODE_COUNT-1){1'b0}},1'b1} << work_node))
                                | (state_changed ? links : {NODE_COUNT{1'b0}});
                cell_drive[work_node] <= 4'h0;
                work_updates <= work_updates + 16'd1;
                if (state_changed)
                    cell_state[work_node] <= next_state;
            end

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
                if ((out_valid && out_ready) && (selected_notify_node == work_node)) begin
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

    // Avoid accidental empty/oversized elaborations that make node IDs or
    // the four-bit lookup node tag ambiguous.
    initial begin
        if (GRID_W < 1 || GRID_H < 1)
            $error("GRID_W and GRID_H must be positive");
        if (NODE_COUNT > 16)
            $error("v1 supports at most 15 fine cells plus one parent");
    end
endmodule
