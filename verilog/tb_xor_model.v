// Testbench for xor_model
`timescale 1ns/1ps
module tb;
    reg [1:0] in_bits;
    wire out_bit;

    xor_model uut(.in_bits(in_bits), .out_bit(out_bit));

    initial begin
        $display("Reading weights.hex and sig_lut.hex from working directory");
        // wait small time for initial blocks to read mem
        #1;
        $display("Testing XOR patterns:");
        $display("in1 in0 | out");
        in_bits = 2'b00; #1; $display("  0   0 | %b", out_bit);
        in_bits = 2'b01; #1; $display("  0   1 | %b", out_bit);
        in_bits = 2'b10; #1; $display("  1   0 | %b", out_bit);
        in_bits = 2'b11; #1; $display("  1   1 | %b", out_bit);
        $finish;
    end
endmodule
