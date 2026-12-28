`timescale 1ns/1ps
module mf_async_sram_128x8_model #(
    parameter integer FUNCTION_ID = 0
) (
    input wire [6:0] address,
    input wire ce_n,
    input wire oe_n,
    input wire we_n,
    output reg [7:0] data_out,
    output reg cycle_done
);
    reg [7:0] mem [0:127];
    integer i;

    function [3:0] table_fn(input integer index);
        integer x, y;
        begin
            x = (index >> 4) & 15;
            y = index & 15;
            case (FUNCTION_ID)
                0: table_fn = (x + y + ((x ^ y) >> 1) + 1) & 15;
                1: table_fn = ((x ^ y) ^ ((x * y) >> 2)) & 15;
                2: table_fn = (x + y) & 15;
                3: table_fn = (x * y) & 15;
                default: table_fn = 4'h0;
            endcase
        end
    endfunction

    initial begin
        data_out = 8'h00;
        cycle_done = 1'b0;
        for (i=0; i<128; i=i+1)
            mem[i] = {table_fn(2*i+1), table_fn(2*i)};
    end

    // Simulation-only access delay; not a hardware clock cycle or real SRAM spec.
    always @(negedge ce_n) begin
        cycle_done = 1'b0;
        #4;
        if (!ce_n && !oe_n && we_n) begin
            data_out = mem[address];
            cycle_done = 1'b1;
        end
    end

    always @(posedge ce_n) begin
        cycle_done = 1'b0;
        data_out = 8'h00;
    end
endmodule

module tb_matrixflow_fp4_async_sram_array_2x2;
    reg reset_n = 0;
    reg [3:0] left0_data=0, top0_data=0, left1_data=0, top1_data=0;
    reg left0_req=0, top0_req=0, left1_req=0, top1_req=0;
    wire left0_ack, top0_ack, left1_ack, top1_ack;
    wire [3:0] sink_data;
    wire sink_req;
    reg sink_ack=0;

    wire [6:0] addr00, addr01, addr10, addr11;
    wire ce00, oe00, we00, done00;
    wire ce01, oe01, we01, done01;
    wire ce10, oe10, we10, done10;
    wire ce11, oe11, we11, done11;
    wire [7:0] dout00, dout01, dout10, dout11;

    integer a,b,c,d,phase,transactions;
    reg [3:0] v00,v01,v10,expected;

    matrixflow_fp4_async_sram_array_2x2 dut (
        .reset_n(reset_n),
        .left0_data(left0_data), .left0_req(left0_req), .left0_ack(left0_ack),
        .top0_data(top0_data), .top0_req(top0_req), .top0_ack(top0_ack),
        .left1_data(left1_data), .left1_req(left1_req), .left1_ack(left1_ack),
        .top1_data(top1_data), .top1_req(top1_req), .top1_ack(top1_ack),
        .sink_data(sink_data), .sink_req(sink_req), .sink_ack(sink_ack),
        .sram_addr00(addr00), .sram_ce_n00(ce00), .sram_oe_n00(oe00), .sram_we_n00(we00), .sram_dout00(dout00), .sram_done00(done00),
        .sram_addr01(addr01), .sram_ce_n01(ce01), .sram_oe_n01(oe01), .sram_we_n01(we01), .sram_dout01(dout01), .sram_done01(done01),
        .sram_addr10(addr10), .sram_ce_n10(ce10), .sram_oe_n10(oe10), .sram_we_n10(we10), .sram_dout10(dout10), .sram_done10(done10),
        .sram_addr11(addr11), .sram_ce_n11(ce11), .sram_oe_n11(oe11), .sram_we_n11(we11), .sram_dout11(dout11), .sram_done11(done11)
    );

    mf_async_sram_128x8_model #(.FUNCTION_ID(0)) mem00(addr00,ce00,oe00,we00,dout00,done00);
    mf_async_sram_128x8_model #(.FUNCTION_ID(1)) mem01(addr01,ce01,oe01,we01,dout01,done01);
    mf_async_sram_128x8_model #(.FUNCTION_ID(2)) mem10(addr10,ce10,oe10,we10,dout10,done10);
    mf_async_sram_128x8_model #(.FUNCTION_ID(3)) mem11(addr11,ce11,oe11,we11,dout11,done11);

    function [3:0] f0(input [3:0] x,input [3:0] y);
        f0=(x+y+((x^y)>>1)+1)&15;
    endfunction
    function [3:0] f1(input [3:0] x,input [3:0] y);
        f1=((x^y)^((x*y)>>2))&15;
    endfunction
    function [3:0] f2(input [3:0] x,input [3:0] y);
        f2=(x+y)&15;
    endfunction
    function [3:0] f3(input [3:0] x,input [3:0] y);
        f3=(x*y)&15;
    endfunction

    task automatic run_one(input integer x0,input integer y0,input integer x1,input integer y1,input integer order);
        integer stall,n;
        begin
            left0_data=x0&15; top0_data=y0&15;
            left1_data=x1&15; top1_data=y1&15;
            case(order&3)
                0: begin left0_req=1; #1; top1_req=1; #1; top0_req=1; #1; left1_req=1; end
                1: begin top0_req=1; #1; left1_req=1; #1; left0_req=1; #1; top1_req=1; end
                2: begin left1_req=1; #1; top1_req=1; #1; left0_req=1; #1; top0_req=1; end
                3: begin top1_req=1; #1; left0_req=1; #1; left1_req=1; #1; top0_req=1; end
            endcase

            wait(sink_req===1'b1);
            v00=f0(left0_data,top0_data);
            v01=f1(v00,top1_data);
            v10=f2(left1_data,v00);
            expected=f3(v10,v01);
            if(sink_data!==expected)
                $fatal(1,"SRAM 2x2 mismatch (%0d,%0d,%0d,%0d): got %0d expected %0d",
                       x0,y0,x1,y1,sink_data,expected);

            for(stall=0;stall<((order%7)+1);stall=stall+1) begin
                #1;
                if(sink_req!==1'b1 || sink_data!==expected)
                    $fatal(1,"sink data/request changed under backpressure");
                if(left0_ack || top0_ack || left1_ack || top1_ack)
                    $fatal(1,"input ack released before sink acceptance");
            end

            sink_ack=1;
            wait(left0_ack && top0_ack && left1_ack && top1_ack);
            #1;
            left0_req=0; top0_req=0; left1_req=0; top1_req=0; sink_ack=0;
            wait(sink_req===1'b0);
            wait(!left0_ack && !top0_ack && !left1_ack && !top1_ack);
            #1;
            transactions=transactions+1;
        end
    endtask

    initial begin
        transactions=0;
        #2 reset_n=1;
        phase=0;
        for(a=0;a<16;a=a+1)
          for(b=0;b<16;b=b+1)
            for(c=0;c<16;c=c+1)
              for(d=0;d<16;d=d+1) begin
                run_one(a,b,c,d,phase);
                phase=phase+1;
              end
        if(transactions!=65536)
            $fatal(1,"expected 65536 transactions, got %0d",transactions);
        $display("PASS: 65536 combinations over four independent 128x8 SRAM truth tables; 262144 local reads; fork/join; variable backpressure; no clock");
        $finish;
    end

    initial begin
        #10000000;
        $fatal(1,"timeout: asynchronous SRAM array deadlock");
    end
endmodule
