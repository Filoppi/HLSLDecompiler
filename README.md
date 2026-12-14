# Introduction
Translate hlsl shader binary to dxbc or hlsl source code. You can use it alone, or as a shader processing tool in RenderDoc to decompile shader. Although the decompiled result looks very like the disassembly, you can edit the decompiled source code and refresh to see the change in RenderDoc. It's very useful while learning and analyzing rendering techniques in games if you don't have source code.

# Features
- Support shader model 4 and shader model 5
- Covert shader binary to dxbc or hlsl source code
- Covert dxbc source code to shader binary, you can modify dxbc code and apply modification to pipeline state

# Getting started
```shell
# Compile
git clone https://github.com/YUZHIGUIYI/HLSLDecompiler.git
cd HLSLDecompiler
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config=Release
# Usage
# Visual Studio puts Release builds in bin/Release. Ninja uses bin.
cd bin/Release
./CMD_Decompiler.exe -D -V path/to/shader.cso
```

`-D` writes an `.hlsl` file alongside each input. Add `-V` to recompile the generated code before writing it. A successful compile does not guarantee identical rendering. `--wait-for-debugger` pauses for Enter before and after processing.

# Regression tests
Run `.\tests\roundtrip.ps1` in a Visual Studio Developer PowerShell with the Windows SDK installed. For a Ninja build, pass `-Decompiler .\bin\CMD_Decompiler.exe`. The tests compile vertex, pixel and compute shaders with and without reflection, then decompile and recompile each one in `build\roundtrip`.

# Integrate into RenderDoc
1. Put `HLSLDecompilerWrapper.bat` and `CMD_Decompiler.exe` in the same directory
2. RenderDoc -> Tools -> Settings -> Shader Viewer -> Add
    | Field | Value |
    |------|:--------------:|
    | Name | HLSLDecompiler |
    | Tool Type | Custom Tool |
    | Executable | Set absolute path of `HLSLDecompilerWrapper.bat` |
    | Command Line | {input_file} |
    | Input/Output | DXBC/HLSL |

3. RenderDoc -> Pipeline State View -> Choose Any Shader Stage -> Edit -> Decompile with ${Name}
4. Modify shader as you wish, and click Refresh button to see the change
