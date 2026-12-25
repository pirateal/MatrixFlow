module tb_matrixflow_six_axis_bucket_lookup_frontend;
    localparam AXW=4, DEPTH=2, LIMIT=4, IDW=8, SLOTW=1, COUNTW=3;
    reg clk=0, rst=1, req_valid=0;
    always #5 clk=~clk;
    reg [6*AXW-1:0] req_coordinate=0;
    wire response_valid;
    wire [LIMIT-1:0] candidate_valid;
    wire [LIMIT*IDW-1:0] candidate_ids;
    wire [COUNTW-1:0] candidate_count;
    wire overflow;
    reg [5:0] write_enable=0, clear_enable=0, write_bucket_overflow=0;
    reg [6*AXW-1:0] write_coordinate=0;
    reg [6*SLOTW-1:0] write_slot=0;
    reg [6*IDW-1:0] write_candidate_id=0;

    matrixflow_six_axis_bucket_lookup_frontend #(
        .AXIS_WIDTH(AXW), .AXIS_CARDINALITY(16),
        .BUCKET_DEPTH(DEPTH), .CANDIDATE_LIMIT(LIMIT),
        .ID_WIDTH(IDW), .SLOT_WIDTH(SLOTW), .COUNT_WIDTH(COUNTW)
    ) dut (
        .clk(clk), .rst(rst), .req_valid(req_valid),
        .req_coordinate(req_coordinate), .response_valid(response_valid),
        .candidate_valid(candidate_valid), .candidate_ids(candidate_ids),
        .candidate_count(candidate_count), .overflow(overflow),
        .write_enable(write_enable), .clear_enable(clear_enable),
        .write_coordinate(write_coordinate), .write_slot(write_slot),
        .write_candidate_id(write_candidate_id),
        .write_bucket_overflow(write_bucket_overflow)
    );

    task clear_bucket(input integer axis, input [3:0] coordinate);
        begin
            clear_enable[axis]=1;
            write_coordinate[axis*AXW +: AXW]=coordinate;
            @(posedge clk); #1;
            @(negedge clk); clear_enable[axis]=0;
        end
    endtask

    task write_entry(input integer axis, input [3:0] coordinate,
                     input integer slot, input [7:0] id);
        begin
            write_enable[axis]=1;
            write_coordinate[axis*AXW +: AXW]=coordinate;
            write_slot[axis*SLOTW +: SLOTW]=slot;
            write_candidate_id[axis*IDW +: IDW]=id;
            @(posedge clk); #1;
            @(negedge clk); write_enable[axis]=0;
        end
    endtask

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); rst=0;
        clear_bucket(0,5); clear_bucket(1,0); clear_bucket(2,9);
        clear_bucket(3,0); clear_bucket(4,3); clear_bucket(5,0);
        write_entry(0,5,0,8'h17);
        write_entry(2,9,0,8'h17); // duplicate across axes
        write_entry(4,3,1,8'h29); // second unique record

        req_coordinate[0*AXW +: AXW]=5;
        req_coordinate[2*AXW +: AXW]=9;
        req_coordinate[4*AXW +: AXW]=3;
        req_valid=1;
        @(posedge clk); #1;
        if (!response_valid) $fatal(1,"registered directory response missing");
        if (overflow) $fatal(1,"unexpected candidate overflow");
        if (candidate_count !== 2) $fatal(1,"candidate deduplication count incorrect");
        if (candidate_valid[1:0] !== 2'b11) $fatal(1,"candidate valid vector incorrect");
        if (candidate_ids[0 +: IDW] !== 8'h17 ||
            candidate_ids[IDW +: IDW] !== 8'h29)
            $fatal(1,"candidate union IDs incorrect");

        // Mark one addressed bucket incomplete; the next lookup must propagate it.
        @(negedge clk);
        req_valid=0;
        write_bucket_overflow[2]=1;
        write_enable[2]=1;
        write_coordinate[2*AXW +: AXW]=9;
        write_slot[2*SLOTW +: SLOTW]=0;
        write_candidate_id[2*IDW +: IDW]=8'h17;
        @(posedge clk); #1;
        @(negedge clk);
        write_enable[2]=0;
        req_valid=1;
        @(posedge clk); #1;
        if (!response_valid || !overflow)
            $fatal(1,"bucket overflow was not aligned with lookup response");

        $display("PASS: synchronous bucket memory -> candidate gather frontend");
        $finish;
    end
endmodule
