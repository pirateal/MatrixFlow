module tb_matrixflow_six_axis_bucket_memory;
    localparam AXW=4, CARD=16, DEPTH=2, IDW=8, SLOTW=2;
    reg clk=0, rst=1, lookup_valid=0;
    always #5 clk=~clk;
    reg [6*AXW-1:0] lookup_coordinate=0;
    wire read_valid;
    wire [6*DEPTH-1:0] read_bucket_valid;
    wire [6*DEPTH*IDW-1:0] read_candidate_ids;
    wire [5:0] read_bucket_overflow;
    reg [5:0] write_enable=0, clear_enable=0;
    reg [6*AXW-1:0] write_coordinate=0;
    reg [6*SLOTW-1:0] write_slot=0;
    reg [6*IDW-1:0] write_candidate_id=0;
    reg [5:0] write_bucket_overflow=0;

    matrixflow_six_axis_bucket_memory #(
        .AXIS_WIDTH(AXW), .AXIS_CARDINALITY(CARD),
        .BUCKET_DEPTH(DEPTH), .ID_WIDTH(IDW), .SLOT_WIDTH(SLOTW)
    ) dut (
        .clk(clk), .rst(rst), .lookup_valid(lookup_valid),
        .lookup_coordinate(lookup_coordinate), .read_valid(read_valid),
        .read_bucket_valid(read_bucket_valid), .read_candidate_ids(read_candidate_ids),
        .read_bucket_overflow(read_bucket_overflow), .write_enable(write_enable),
        .clear_enable(clear_enable), .write_coordinate(write_coordinate),
        .write_slot(write_slot), .write_candidate_id(write_candidate_id),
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
                     input integer slot, input [7:0] id, input overflow);
        begin
            write_enable[axis]=1;
            write_coordinate[axis*AXW +: AXW]=coordinate;
            write_slot[axis*SLOTW +: SLOTW]=slot;
            write_candidate_id[axis*IDW +: IDW]=id;
            write_bucket_overflow[axis]=overflow;
            @(posedge clk); #1;
            @(negedge clk); write_enable[axis]=0;
        end
    endtask

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); rst=0;

        // Every queried bucket is explicitly initialized. The RTL intentionally
        // does not reset the RAM arrays, preserving block-memory inference.
        clear_bucket(0,5);
        clear_bucket(1,0);
        clear_bucket(2,9);
        clear_bucket(3,0);
        clear_bucket(4,0);
        clear_bucket(5,0);
        // Two different axis banks accept writes on the same clock edge.
        @(negedge clk);
        write_enable[0]=1;
        write_enable[2]=1;
        write_coordinate[0*AXW +: AXW]=5;
        write_coordinate[2*AXW +: AXW]=9;
        write_slot[0*SLOTW +: SLOTW]=0;
        write_slot[2*SLOTW +: SLOTW]=0;
        write_candidate_id[0*IDW +: IDW]=8'h17;
        write_candidate_id[2*IDW +: IDW]=8'h29;
        write_bucket_overflow[2]=1;
        @(posedge clk); #1;
        @(negedge clk);
        write_enable=0;
        write_bucket_overflow=0;
        write_entry(0,5,1,8'h18,0);
        // Slot 2 is outside a depth-2 bucket and must be ignored.
        write_entry(0,5,2,8'hff,0);

        lookup_coordinate[0*AXW +: AXW]=5;
        lookup_coordinate[2*AXW +: AXW]=9;
        lookup_valid=1;
        @(posedge clk); #1;
        if (!read_valid) $fatal(1,"synchronous read_valid missing");
        if (read_bucket_valid[0*DEPTH +: DEPTH] !== 2'b11)
            $fatal(1,"axis 0 bucket valid bits incorrect");
        if (read_candidate_ids[(0*DEPTH+0)*IDW +: IDW] !== 8'h17 ||
            read_candidate_ids[(0*DEPTH+1)*IDW +: IDW] !== 8'h18)
            $fatal(1,"axis 0 bucket IDs incorrect");
        if (read_bucket_valid[2*DEPTH] !== 1'b1 ||
            read_candidate_ids[(2*DEPTH)*IDW +: IDW] !== 8'h29)
            $fatal(1,"axis 2 bucket read incorrect");
        if (read_bucket_valid[1*DEPTH +: DEPTH] !== 0 ||
            read_bucket_valid[3*DEPTH +: DEPTH] !== 0 ||
            read_bucket_valid[4*DEPTH +: DEPTH] !== 0 ||
            read_bucket_valid[5*DEPTH +: DEPTH] !== 0)
            $fatal(1,"cleared empty buckets should have no valid entries");
        if (read_bucket_valid[0*DEPTH +: DEPTH] !== 2'b11)
            $fatal(1,"out-of-range slot write modified a valid bucket");
        if (read_bucket_overflow !== 6'b000100)
            $fatal(1,"per-axis overflow metadata incorrect");

        // Invalid cycles clear the response-valid/data view.
        @(negedge clk); lookup_valid=0;
        @(posedge clk); #1;
        if (read_valid || read_bucket_valid !== 0)
            $fatal(1,"invalid cycle did not clear read outputs");

        // Clear one bucket, rewrite one slot, and confirm the old slot vanished.
        clear_bucket(0,5);
        write_entry(0,5,0,8'h55,0);
        @(negedge clk); lookup_valid=1;
        @(posedge clk); #1;
        if (!read_valid || read_bucket_valid[0*DEPTH +: DEPTH] !== 2'b01)
            $fatal(1,"clear/rewrite did not reset the bucket valid bitmap");
        if (read_candidate_ids[(0*DEPTH)*IDW +: IDW] !== 8'h55)
            $fatal(1,"clear/rewrite returned the wrong candidate ID");

        $display("PASS: six parallel synchronous bucket banks, address decode and overflow metadata");
        $finish;
    end
endmodule
