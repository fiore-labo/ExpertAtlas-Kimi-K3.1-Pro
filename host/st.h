// st.h: minimal JSON + safetensors header reader (host side, better C).
#pragma once
#include <stdint.h>
#include <string>
#include <vector>
#include <unordered_map>

enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
struct jnode {
    int type;
    double num;
    std::string str;
    std::vector<jnode> arr;
    std::vector<std::pair<std::string, jnode> > obj;
};
// parse a JSON text; returns 0 on success
int json_parse(const char* text, size_t len, jnode* out);
const jnode* json_get(const jnode* obj, const char* key);

struct st_tensor {
    std::string dtype;            // "BF16", "F16", "F32", "I16", "I32", ...
    std::vector<int64_t> shape;
    int64_t begin, end;           // byte offsets inside the data section
};
struct st_file {
    std::string path;
    int64_t data_base;            // file offset of the data section
    int64_t data_bytes;
    std::unordered_map<std::string, st_tensor> tensors;
};
// read the header of a .safetensors file
int st_open(const char* path, st_file* f);
// read the whole data section of f into dev (cudaMalloc'd, f->data_bytes bytes) through a pinned staging buffer
int st_load_data(const st_file* f, void* dev, void* pinned, size_t pinned_bytes);
// read the bytes [begin, end) of the data section into dev (same staging)
int st_load_range(const st_file* f, int64_t begin, int64_t end, void* dev, void* pinned, size_t pinned_bytes);
int64_t st_dtype_size(const std::string& dt);
// read a whole text file
int read_text(const char* path, std::string* out);
