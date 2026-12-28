`timescale 1ns/1ps
module mf_fp4_guarded_sram_data_model #(
    parameter integer READ_DELAY=10,
    parameter integer WRITE_DELAY=12
) (
    input wire [18:0] address,
    input wire ce_n, oe_n, we_n,
    inout wire [7:0] dq,
    output reg [31:0] write_count,
    output reg [31:0] read_count,
    output reg mem_drive_enable
);
    reg [7:0] mem [0:127];
    reg [7:0] mem_drive_data;
    integer i;
    assign dq = mem_drive_enable ? mem_drive_data : 8'hzz;
    initial begin
        write_count=0; read_count=0;
        mem_drive_enable=0; mem_drive_data=0;
        for(i=0;i<128;i=i+1) mem[i]=0;
    end
    always @(negedge ce_n) begin
        mem_drive_enable=0;
        if(!we_n) begin
            #WRITE_DELAY;
            if(!ce_n && oe_n && !we_n) begin
                if((^dq)===1'bx) $fatal(1,"SRAM DQ floating/contended on write");
                if(address[18:7]!==12'b0) $fatal(1,"upper SRAM address nonzero on write");
                mem[address[6:0]]=dq;
                write_count=write_count+1;
            end
        end else begin
            #READ_DELAY;
            if(!ce_n && !oe_n && we_n) begin
                if(address[18:7]!==12'b0) $fatal(1,"upper SRAM address nonzero on read");
                mem_drive_data=mem[address[6:0]];
                mem_drive_enable=1;
                read_count=read_count+1;
            end
        end
    end
    always @(posedge ce_n) mem_drive_enable=0;
endmodule

module tb_matrixflow_fp4_sram_loader_array_guarded_phys_bus_2x2;
    reg ref_clk=0;
    always #5 ref_clk=~ref_clk;
    reg reset_n=1;
    reg config_mode=1;

    reg [3:0] cfg_req=0;
    wire [3:0] cfg_ack;
    reg [27:0] cfg_addr=0;
    reg [31:0] cfg_data=0;
    reg [7:0] logic_image[0:511];
    string image_filename;

    reg [3:0] left0_data=0,top0_data=0,left1_data=0,top1_data=0;
    reg left0_req=0,top0_req=0,left1_req=0,top1_req=0;
    wire left0_ack,top0_ack,left1_ack,top1_ack;
    wire [3:0] sink_data;
    wire sink_req;
    reg sink_ack=0;

    wire [18:0] addr00,addr01,addr10,addr11;
    tri [7:0] dq00,dq01,dq10,dq11;
    wire ce00,oe00,we00,ce01,oe01,we01,ce10,oe10,we10,ce11,oe11,we11;
    wire [31:0] wr00,wr01,wr10,wr11,rd00,rd01,rd10,rd11;
    wire drive00,drive01,drive10,drive11;
    integer i,a,b,c,d,phase,transactions,write_checks,read_checks;
    integer ce_falls00=0,ce_falls01=0,ce_falls10=0,ce_falls11=0;
    reg [3:0] v00,v01,v10,expected;

    matrixflow_fp4_sram_loader_guarded_phys_bus_2x2 dut (
        .ref_clk(ref_clk),.reset_n(reset_n),.config_mode(config_mode),
        .cfg_req00(cfg_req[0]),.cfg_ack00(cfg_ack[0]),.cfg_addr00(cfg_addr[6:0]),.cfg_data00(cfg_data[7:0]),
        .cfg_req01(cfg_req[1]),.cfg_ack01(cfg_ack[1]),.cfg_addr01(cfg_addr[13:7]),.cfg_data01(cfg_data[15:8]),
        .cfg_req10(cfg_req[2]),.cfg_ack10(cfg_ack[2]),.cfg_addr10(cfg_addr[20:14]),.cfg_data10(cfg_data[23:16]),
        .cfg_req11(cfg_req[3]),.cfg_ack11(cfg_ack[3]),.cfg_addr11(cfg_addr[27:21]),.cfg_data11(cfg_data[31:24]),
        .left0_data(left0_data),.left0_req(left0_req),.left0_ack(left0_ack),
        .top0_data(top0_data),.top0_req(top0_req),.top0_ack(top0_ack),
        .left1_data(left1_data),.left1_req(left1_req),.left1_ack(left1_ack),
        .top1_data(top1_data),.top1_req(top1_req),.top1_ack(top1_ack),
        .sink_data(sink_data),.sink_req(sink_req),.sink_ack(sink_ack),
        .sram_addr00(addr00),.sram_dq00(dq00),.sram_ce_n00(ce00),.sram_oe_n00(oe00),.sram_we_n00(we00),
        .sram_addr01(addr01),.sram_dq01(dq01),.sram_ce_n01(ce01),.sram_oe_n01(oe01),.sram_we_n01(we01),
        .sram_addr10(addr10),.sram_dq10(dq10),.sram_ce_n10(ce10),.sram_oe_n10(oe10),.sram_we_n10(we10),
        .sram_addr11(addr11),.sram_dq11(dq11),.sram_ce_n11(ce11),.sram_oe_n11(oe11),.sram_we_n11(we11)
    );

    mf_fp4_guarded_sram_data_model #(.READ_DELAY(10),.WRITE_DELAY(12)) mem00(
        .address(addr00),.ce_n(ce00),.oe_n(oe00),.we_n(we00),.dq(dq00),
        .write_count(wr00),.read_count(rd00),.mem_drive_enable(drive00)
    );
    mf_fp4_guarded_sram_data_model #(.READ_DELAY(12),.WRITE_DELAY(14)) mem01(
        .address(addr01),.ce_n(ce01),.oe_n(oe01),.we_n(we01),.dq(dq01),
        .write_count(wr01),.read_count(rd01),.mem_drive_enable(drive01)
    );
    mf_fp4_guarded_sram_data_model #(.READ_DELAY(14),.WRITE_DELAY(16)) mem10(
        .address(addr10),.ce_n(ce10),.oe_n(oe10),.we_n(we10),.dq(dq10),
        .write_count(wr10),.read_count(rd10),.mem_drive_enable(drive10)
    );
    mf_fp4_guarded_sram_data_model #(.READ_DELAY(16),.WRITE_DELAY(18)) mem11(
        .address(addr11),.ce_n(ce11),.oe_n(oe11),.we_n(we11),.dq(dq11),
        .write_count(wr11),.read_count(rd11),.mem_drive_enable(drive11)
    );

    always @(negedge ce00) begin ce_falls00=ce_falls00+1; end
    always @(negedge ce01) begin ce_falls01=ce_falls01+1; end
    always @(negedge ce10) begin ce_falls10=ce_falls10+1; end
    always @(negedge ce11) begin ce_falls11=ce_falls11+1; end

    function [3:0] f0(input [3:0] x,input [3:0] y);
        begin f0=(x+y+((x^y)>>1)+1)&15; end
    endfunction
    function [3:0] f1(input [3:0] x,input [3:0] y);
        begin f1=((x^y)^((x*y)>>2))&15; end
    endfunction
    function [3:0] f2(input [3:0] x,input [3:0] y);
        begin f2=(x+y)&15; end
    endfunction
    function [3:0] f3(input [3:0] x,input [3:0] y);
        begin f3=(x*y)&15; end
    endfunction

    task automatic program_byte(input integer address);
        begin
            cfg_addr[6:0]=address[6:0];cfg_addr[13:7]=address[6:0];
            cfg_addr[20:14]=address[6:0];cfg_addr[27:21]=address[6:0];
            cfg_data[7:0]=logic_image[address];
            cfg_data[15:8]=logic_image[128+address];
            cfg_data[23:16]=logic_image[256+address];
            cfg_data[31:24]=logic_image[384+address];
            #1 cfg_req=4'b1111;
            wait(cfg_ack===4'b1111);
            #0.001;
            if(address<10)
                $display("WRITE_DIAG addr=%0d time=%0t CE=%b%b%b%b WE=%b%b%b%b DONE=%b%b%b%b counts=%0d,%0d,%0d,%0d DQ=%h,%h,%h,%h",
                    address,$time,ce11,ce10,ce01,ce00,we11,we10,we01,we00,
                    dut.done11,dut.done10,dut.done01,dut.done00,
                    wr00,wr01,wr10,wr11,dq00,dq01,dq10,dq11);
            if(dq00!==cfg_data[7:0]||dq01!==cfg_data[15:8]||
               dq10!==cfg_data[23:16]||dq11!==cfg_data[31:24])
                $fatal(1,"host DQ drive mismatch during write %0d",address);
            if(drive00||drive01||drive10||drive11)
                $fatal(1,"SRAM drove DQ during host write");
            #1 cfg_req=0;
            wait(cfg_ack===0&&ce00&&ce01&&ce10&&ce11);
            #0.001;
            if(dq00!==8'hzz||dq01!==8'hzz||dq10!==8'hzz||dq11!==8'hzz)
                $fatal(1,"DQ not high-Z after write");
            // Respect the SRAM minimum cycle/recovery spacing.
            #10;
            write_checks=write_checks+4;
        end
    endtask

    task automatic run_one(input integer x0,input integer y0,input integer x1,input integer y1,input integer order);
        integer stall;
        begin
            left0_data=x0&15;top0_data=y0&15;left1_data=x1&15;top1_data=y1&15;
            case(order&3)
                0: begin left0_req=1;#1;top1_req=1;#1;top0_req=1;#1;left1_req=1;end
                1: begin top0_req=1;#1;left1_req=1;#1;left0_req=1;#1;top1_req=1;end
                2: begin left1_req=1;#1;top1_req=1;#1;left0_req=1;#1;top0_req=1;end
                3: begin top1_req=1;#1;left0_req=1;#1;left1_req=1;#1;top0_req=1;end
            endcase
            wait(sink_req===1'b1);
            v00=f0(left0_data,top0_data);
            v01=f1(v00,top1_data);
            v10=f2(left1_data,v00);
            expected=f3(v10,v01);
            #0.001;
            if(sink_data!==expected)
                $fatal(1,"guarded bus fabric result mismatch got=%0d expected=%0d",sink_data,expected);
            if(!(drive00&&drive01&&drive10&&drive11))
                $fatal(1,"all SRAMs should drive their data during the stalled sink transaction");
            if(dut.done00!==1'b1||dut.done01!==1'b1||dut.done10!==1'b1||dut.done11!==1'b1)
                $fatal(1,"local timing guards had not completed before sink request");
            if(dut.bus00.host_drive_enable||dut.bus01.host_drive_enable||
               dut.bus10.host_drive_enable||dut.bus11.host_drive_enable)
                $fatal(1,"host did not release DQ buses during reads");

            for(stall=0;stall<((order%7)+1);stall=stall+1) begin
                #1;
                if(sink_req!==1||sink_data!==expected)
                    $fatal(1,"sink output changed under backpressure");
                if(left0_ack||top0_ack||left1_ack||top1_ack)
                    $fatal(1,"boundary request acknowledged before sink accepts output");
            end

            sink_ack=1;
            wait(left0_ack&&top0_ack&&left1_ack&&top1_ack);
            #1;
            left0_req=0;top0_req=0;left1_req=0;top1_req=0;sink_ack=0;
            wait(sink_req===0);
            wait(!left0_ack&&!top0_ack&&!left1_ack&&!top1_ack);
            wait(ce00&&ce01&&ce10&&ce11);
            #1;
            if(dq00!==8'hzz||dq01!==8'hzz||dq10!==8'hzz||dq11!==8'hzz)
                $fatal(1,"DQ bus not high-Z after read cycle");
            if(drive00||drive01||drive10||drive11)
                $fatal(1,"SRAM DQ drivers failed to release");
            // Preserve at least 10ns of CE#-inactive recovery before reaccess.
            #10;
            read_checks=read_checks+4;
            transactions=transactions+1;
        end
    endtask

    initial begin
        #1 reset_n=0;
        #11 reset_n=1;
        if(!$value$plusargs("IMAGE=%s",image_filename))
            image_filename="fp4_sram_loader_array.mem";
        $readmemh(image_filename,logic_image);
        for(i=0;i<512;i=i+1)
            if((^logic_image[i])===1'bx)
                $fatal(1,"missing configuration image byte %0d",i);
        transactions=0;write_checks=0;read_checks=0;
        for(i=0;i<128;i=i+1) program_byte(i);
        $display("WRITE_TOTAL_DIAG model=%0d,%0d,%0d,%0d CE_FALLS=%0d,%0d,%0d,%0d done=%b%b%b%b",
                 wr00,wr01,wr10,wr11,ce_falls00,ce_falls01,ce_falls10,ce_falls11,
                 dut.done11,dut.done10,dut.done01,dut.done00);
        if(wr00!=128||wr01!=128||wr10!=128||wr11!=128)
            $fatal(1,"write counts wrong %0d,%0d,%0d,%0d",wr00,wr01,wr10,wr11);
        if(write_checks!=512) $fatal(1,"write bus checks wrong");
        #1 config_mode=0;#1;
        phase=0;
        for(a=0;a<16;a=a+1)
          for(b=0;b<16;b=b+1)
            for(c=0;c<16;c=c+1)
              for(d=0;d<16;d=d+1) begin
                run_one(a,b,c,d,phase);phase=phase+1;
              end
        if(transactions!=65536) $fatal(1,"transaction count wrong %0d",transactions);
        if(rd00!=65536||rd01!=65536||rd10!=65536||rd11!=65536)
            $fatal(1,"read counts wrong %0d,%0d,%0d,%0d",rd00,rd01,rd10,rd11);
        if(read_checks!=262144) $fatal(1,"read bus checks wrong %0d",read_checks);
        $display("PASS: four SRAM banks; local 100MHz completion guards; 512 writes; 65536 end-to-end combinations; 262144 reads; high-Z bus checks; asynchronous FP4 datapath; no global compute clock");
        $finish;
    end
    initial begin
        #100000000;
        $fatal(1,"timeout: guarded four-bank SRAM fabric deadlock");
    end
endmodule
