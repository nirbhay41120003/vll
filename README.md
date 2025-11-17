XOR NN -> Verilog workflow



to run the code 
wsl -e bash -lc "cd /mnt/c/Windows/System32/vll && iverilog -o tb_xor verilog/tb_xor_model.v verilog/xor_model.v && vvp tb_xor"



Files created:
 - xor_train.py : Pure-Python trainer (no external deps) that trains a 2-2-1 NN on XOR, quantizes weights to Q2.13, and writes `weights.hex` and `sig_lut.hex`.
 - weights.hex : (generated) 16-bit signed hex words (ordering described in `weights_info.txt`).
 - sig_lut.hex : (generated) sigmoid LUT in same fixed-point format (Q2.13), size 1024.
 - verilog/xor_model.v : Behavioral Verilog that reads `weights.hex` and `sig_lut.hex` with $readmemh and performs inference.
 - verilog/tb_xor_model.v : Testbench which exercises the four XOR inputs and prints outputs.
 - weights_info.txt : (generated) human readable weight floats and ordering.

How to run the Python trainer (on Windows or WSL):

  python xor_train.py

This will write `weights.hex`, `sig_lut.hex`, `weights_info.txt`, and `weights.csv` in the current directory.

How to run Verilog simulation in WSL (recommended):
1) Install Icarus Verilog in WSL (Ubuntu example):

   sudo apt update; sudo apt install -y iverilog

2) Move to the project directory (from Windows PowerShell you can do):

   wsl -e bash -lc "cd /mnt/c/Windows/System32/vll && iverilog -o tb_xor tb_xor_model.v xor_model.v && vvp tb_xor && rm tb_xor"

(Or run the same commands interactively inside WSL.)

Notes:
 - The Verilog sources expect `weights.hex` and `sig_lut.hex` to be present in the directory where simulation is run.
 - Fixed-point format: signed 16-bit Q2.13 (scale = 8192). Layout: W1_row0 (w00,w01,b0), W1_row1 (w10,w11,b1), W2 (w0,w1,b)
 - If you change the network architecture in the Python script, update the Verilog ordering accordingly.

If you want, I can now run the Python trainer here to create the hex files and show the results. If you'd like me to also run the Verilog simulation via WSL, tell me and I'll attempt it (I'll run the required commands and report if WSL/iverilog is missing).