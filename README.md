# Introduction
Translate hlsl shader binary to dxbc or hlsl source code. You can use it alone, or as a shader processing tool in RenderDoc to decompile shader. Although the decompiled result looks very like the disassembly, you can edit the decompiled source code and refresh to see the change in RenderDoc. It's very useful while learning and analyzing rendering techniques in games if you don't have source code.

# Features
- Support shader model 4 and shader model 5
- Covert shader binary to dxbc or hlsl source code
- Covert dxbc source code to shader binary, you can modify dxbc code and apply modification to pipeline state

# Getting started
```shell
# Compile
git clone https://github.com/Filoppi/HLSLDecompiler.git
cd HLSLDecompiler
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config=Release
# Usage
# Visual Studio puts Release builds in bin/Release. Ninja uses bin.
cd bin/Release
./CMD_Decompiler.exe -D -V path/to/shader.cso
```

`-D` writes an `.hlsl` file alongside each input. Add `-V` to recompile the generated code with FXC at both optimization levels 0 and 3 before writing it. A successful compile does not guarantee identical rendering. `--wait-for-debugger` pauses for Enter before and after processing.

# Names and embedded source
The decompiler uses reflected constant buffer, texture and sampler names when available. If a name needs to change, for example when a sampler and texture share a name or a name starts with `$`, a comment records the original spelling. Stripped bindings use generated names.

```shell
./CMD_Decompiler.exe -D -V --debug-source path/to/shader.cso
```

`--debug-source` appends embedded source files from DXBC `SDBG` and `SPDB` chunks as line comments in the same HLSL file. The active code still comes from decompiling the instructions. If a `PRIV` chunk only names an external PDB, the comment gives its filename. The tool never opens paths from the shader. With no debug data the output stays the same.

Check the comments before sharing the file. They can include original source code and local build paths.

# Regression tests
Run `.\tests\roundtrip.ps1` in a Visual Studio Developer PowerShell with the Windows SDK installed. For a Ninja build, pass `-Decompiler .\bin\CMD_Decompiler.exe`. The tests compile vertex, pixel and compute shaders with and without reflection, then decompile and recompile each one in `build\roundtrip`. They compare register assignments after optimization and check packed constants, swizzles, masks and SM 5.1 resource arrays. Use a Windows SDK version of FXC with SM 5.1 support.

# DXBC coverage
The HLSL path handles SM 4 and 5 vertex, pixel and compute shaders and single-stream geometry shaders. SM 5.1 support includes register spaces, bounded descriptor arrays and non-uniform indexing. A stripped shader can lose field names and types, so some accesses use raw constant buffer vectors.

Check generated signatures before replacing one stage of a pipeline. FXC can compact gaps in vertex inputs or move rasterizer-generated inputs such as `SV_IsFrontFace`. Hull and domain shaders, multiple geometry streams, double-precision instructions, `msad` and subroutine calls remain outside the tested coverage.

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

# License
This fork is distributed under the GNU General Public License version 3, see `LICENSE`. It includes code from 3Dmigoto releases that were already under GPLv3.
The original MIT notice of the 3Dmigoto project authors (listed in `AUTHORS.txt`) is kept in `LICENSE.MIT`. `crc32c.cpp` and `pstdint.h` keep the licenses stated in their headers.
