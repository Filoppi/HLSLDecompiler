#include "debug_source.h"
#include "log.h"

#include <d3d10_1.h>
#include <d3d10_1shader.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>

namespace
{
    // Debug data is optional. Never follow a filename or include from the input.
    struct Bytes
    {
        const char *data;
        size_t size;

        Bytes slice(size_t offset, size_t length) const
        {
            if (offset > size || length > size - offset)
                throw std::runtime_error("invalid debug data range");
            return { data + offset, length };
        }

        Bytes tail(size_t offset) const { return slice(offset, size - offset); }

        template<class T = uint32_t>
        T read(size_t offset) const
        {
            T value;
            std::memcpy(&value, slice(offset, sizeof(T)).data, sizeof(T));
            return value;
        }

        std::string text() const
        {
            const char *end = static_cast<const char *>(std::memchr(data, 0, size));
            return std::string(data, end ? size_t(end - data) : size);
        }
    };

    // Line comments also protect nested block comments and preprocessor directives.
    void comment(std::string &output, Bytes source, const char *prefix = "// ")
    {
        if (source.size && !source.data[source.size - 1]) --source.size;
        if (!source.size || std::memchr(source.data, 0, source.size)) return;

        output += prefix;
        for (size_t i = 0; i < source.size; ++i)
        {
            unsigned char ch = source.data[i];
            if (ch == '\r' || ch == '\n')
            {
                if (ch == '\r' && i + 1 < source.size && source.data[i + 1] == '\n') ++i;
                if (output.back() == '\\') output += ' ';
                output += '\n';
                if (i + 1 < source.size) output += "// ";
            }
            else
                output += ch < 32 && ch != '\t' ? ' ' : ch;
        }
        if (output.back() == '\\') output += ' ';
        if (output.back() != '\n') output += '\n';
    }

    void appendFile(std::string &output, const std::string &name, Bytes source)
    {
        comment(output, { name.data(), name.size() }, "\n// Embedded source: ");
        comment(output, source);
    }

    void appendSDBG(std::string &output, Bytes chunk)
    {
        auto header = chunk.read<D3D10_SHADER_DEBUG_INFO>(0);
        Bytes body = chunk.tail(header.Size);
        Bytes files = body.tail(header.FileInfo);
        Bytes strings = body.tail(header.StringOffset);
        size_t remaining = strings.size;
        for (size_t i = 0; i < header.Files; ++i)
        {
            auto file = files.read<D3D10_SHADER_DEBUG_FILE_INFO>(i * sizeof(D3D10_SHADER_DEBUG_FILE_INFO));
            if (file.FileLen > remaining || file.FileNameLen > remaining - file.FileLen)
                throw std::runtime_error("invalid SDBG file sizes");
            remaining -= file.FileLen + file.FileNameLen;
            appendFile(output, strings.slice(file.FileName, file.FileNameLen).text(), strings.slice(file.FileData, file.FileLen));
        }
    }

    // SPDB contains a Microsoft MSF 7.0 PDB. Only read the directory, the PDB
    // info stream and the named /src/files/ streams, never the symbol records.
    void appendSPDB(std::string &output, Bytes pdb)
    {
        static const char magic[] = "Microsoft C/C++ MSF 7.00\r\n\x1a" "DS\0\0";
        if (std::memcmp(pdb.slice(0, sizeof(magic)).data, magic, sizeof(magic)))
            throw std::runtime_error("unsupported SPDB format");
        size_t pageSize = pdb.read(32);
        if (pageSize < 512 || pageSize > 65536 || (pageSize & (pageSize - 1)))
            throw std::runtime_error("invalid PDB page size");
        auto page = [&](size_t index) {
            if (index >= pdb.size / pageSize) throw std::runtime_error("invalid PDB page");
            return pdb.slice(index * pageSize, pageSize);
        };
        auto pages = [&](size_t length) { return length / pageSize + (length % pageSize != 0); };
        auto collect = [&](Bytes indices, size_t length) {
            if (length > pdb.size) throw std::runtime_error("invalid PDB stream size");
            std::string data;
            data.reserve(length);
            for (size_t i = 0; i < pages(length); ++i)
                data.append(page(indices.read(i * 4)).data, (std::min)(length - data.size(), pageSize));
            return data;
        };

        std::string directory = collect(page(pdb.read(52)), pdb.read(44));
        Bytes dir{ directory.data(), directory.size() };
        size_t count = dir.read(0);
        if (count < 2 || count > (dir.size - 4) / 4) throw std::runtime_error("invalid PDB stream count");
        Bytes blocks = dir.tail(4 + count * 4);
        std::vector<Bytes> streams;
        for (size_t i = 0; i < count; ++i)
        {
            uint32_t length = dir.read(4 + i * 4);
            size_t bytes = length == UINT32_MAX ? 0 : pages(length) * 4;
            streams.push_back(blocks.slice(0, bytes));
            blocks = blocks.tail(bytes);
        }

        std::string info = collect(streams[1], dir.read(8));
        Bytes names{ info.data(), info.size() };
        Bytes strings = names.slice(32, names.read(28));
        Bytes table = names.tail(32 + strings.size);
        size_t entries = table.read(0);
        table = table.tail(8);
        // Skip the present and deleted bit vectors before the (name offset, stream ID) pairs.
        for (int i = 0; i < 2; ++i)
        {
            size_t words = table.read(0);
            table = table.tail(4);
            if (words > table.size / 4) throw std::runtime_error("invalid PDB name table");
            table = table.tail(words * 4);
        }

        std::map<size_t, std::string> files;
        size_t remaining = pdb.size;
        for (size_t i = 0; i < entries; ++i)
        {
            Bytes name = strings.tail(table.read(i * 8));
            size_t id = table.read(i * 8 + 4);
            if (name.size < 11 || std::memcmp(name.data, "/src/files/", 11)) continue;
            if (id >= count) throw std::runtime_error("invalid PDB source stream");
            size_t length = dir.read(4 + id * 4);
            std::string path = name.tail(11).text();
            if (length > remaining || path.size() > remaining - length)
                throw std::runtime_error("invalid PDB source size");
            remaining -= length + path.size();
            files.emplace(id, path);
        }
        for (const auto &file : files)
        {
            std::string source = collect(streams[file.first], dir.read(4 + file.first * 4));
            appendFile(output, file.second, { source.data(), source.size() });
        }
    }
}

void AppendDebugSource(std::string &output, const std::vector<char> &bytecode)
{
    Bytes dxbc{ bytecode.data(), bytecode.size() };
    if (dxbc.size < 32 || std::memcmp(dxbc.data, "DXBC", 4)) return;
    size_t start = output.size();
    try
    {
        dxbc = dxbc.slice(0, dxbc.read(24));
        size_t count = dxbc.read(28);
        size_t remaining = dxbc.size;
        for (size_t i = 0; i < count; ++i)
        {
            Bytes part = dxbc.tail(dxbc.read(32 + i * 4));
            Bytes data = part.slice(8, part.read(4));
            if (data.size > remaining) throw std::runtime_error("invalid DXBC chunk sizes");
            remaining -= data.size;
            if (!std::memcmp(part.data, "SDBG", 4))
                appendSDBG(output, data);
            else if (!std::memcmp(part.data, "SPDB", 4))
                appendSPDB(output, data);
            else if (!std::memcmp(part.data, "PRIV", 4) && data.size > 16)
            {
                // Some shaders only carry an external PDB name after a 16-byte GUID.
                std::string path = data.tail(16).text();
                if (path.size() > 4 && !_stricmp(path.c_str() + path.size() - 4, ".pdb"))
                {
                    comment(output, { path.data(), path.size() }, "\n// External PDB: ");
                }
            }
        }
        if (output.size() == start) LogInfo("    No embedded source or PDB name found\n");
    }
    catch (const std::exception &e)
    {
        output.resize(start);
        LogInfo("    Skipping debug source: %s\n", e.what());
    }
}
