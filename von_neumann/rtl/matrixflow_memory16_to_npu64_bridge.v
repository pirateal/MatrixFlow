// Bridge a 32-bit byte-addressed 64-bit NPU read to the CPU's
// 256 x 16-bit shared-memory word interface.
//
// One NPU request becomes four sequential 16-bit reads. The returned vector
// is little-endian by word: first addressed word -> rsp_data[15:0].
// The bridge allows one outstanding NPU request and holds each memory
// request/address stable until mem_req_ready.
module matrixflow_memory16_to_npu64_bridge (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        req_valid,
    output wire        req_ready,
    input  wire [31:0] req_addr,
    output wire        rsp_valid,
    input  wire        rsp_ready,
    output wire [63:0] rsp_data,
    output wire        rsp_error,

    output wire        mem_req_valid,
    input  wire        mem_req_ready,
    output wire [7:0]  mem_req_addr,
    input  wire [15:0] mem_read_data
);
    localparam [1:0] ST_IDLE = 2'd0;
    localparam [1:0] ST_WORD = 2'd1;
    localparam [1:0] ST_RESP = 2'd2;
    localparam [1:0] ST_ERR  = 2'd3;

    reg [1:0] state;
    reg [7:0] base_word_addr;
    reg [1:0] word_index;
    reg [63:0] assembled_data;

    assign req_ready = (state == ST_IDLE);
    assign rsp_valid = (state == ST_RESP) || (state == ST_ERR);
    assign rsp_data = assembled_data;
    assign rsp_error = (state == ST_ERR);

    assign mem_req_valid = (state == ST_WORD);
    assign mem_req_addr = base_word_addr + {6'b0, word_index};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            base_word_addr <= 8'b0;
            word_index <= 2'b0;
            assembled_data <= 64'b0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (req_valid && req_ready) begin
                        if ((req_addr[2:0] != 3'b000) ||
                            (req_addr[31:9] != 23'b0) ||
                            (req_addr[8:0] > 9'h1F8)) begin
                            assembled_data <= 64'b0;
                            state <= ST_ERR;
                        end else begin
                            base_word_addr <= req_addr[8:1];
                            word_index <= 2'b0;
                            assembled_data <= 64'b0;
                            state <= ST_WORD;
                        end
                    end
                end

                ST_WORD: begin
                    if (mem_req_valid && mem_req_ready) begin
                        assembled_data[16*word_index +: 16] <= mem_read_data;
                        if (word_index == 2'd3) begin
                            state <= ST_RESP;
                        end else begin
                            word_index <= word_index + 1'b1;
                        end
                    end
                end

                ST_RESP, ST_ERR: begin
                    if (rsp_valid && rsp_ready)
                        state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
