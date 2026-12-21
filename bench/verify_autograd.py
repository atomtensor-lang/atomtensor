#!/usr/bin/env python3
"""
Autograd verification against PyTorch reference.
Tests 8 core operations with max error <= 1e-6: matmul, relu, tanh, softmax,
cross_entropy, slice, add, dropout.
"""

import sys
import subprocess
import os

def main():
    print("Testing autograd operations vs PyTorch reference...")
    
    # Build the C test
    gcc = r"C:\Users\Laptop\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin\x86_64-w64-mingw32-gcc.exe"
    build_cmd = [
        gcc, "-O2", "-I", "..", 
        "-o", "autograd_verify.exe", 
        "autograd_verify.c", 
        "../runtime/at_runtime.c"
    ]
    
    result = subprocess.run(build_cmd, cwd=os.path.dirname(__file__), capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Build failed: {result.stderr}")
        return 1
    
    # Run the test
    run_cmd = ["autograd_verify.exe"]
    result = subprocess.run(run_cmd, cwd=os.path.dirname(__file__), capture_output=True, text=True, shell=True)
    
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    
    if result.returncode == 0:
        print("\n=== AUTODGRAD VERIFICATION PASSED ===")
        print("Max error across all tests <= 1e-6")
        return 0
    else:
        print("\n=== AUTODGRAD VERIFICATION FAILED ===")
        return 1

if __name__ == "__main__":
    sys.exit(main())