// st.cpp: minimal JSON parser + safetensors reader (host, better C).
#include "st.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>

struct jparser { const char* s; size_t n, i; };

static void jskip(jparser* p) {
    while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\n' || p->s[p->i] == '\r' || p->s[p->i] == '\t')) p->i++;
}

static int jvalue(jparser* p, jnode* out);

static int jstring(jparser* p, std::string* out) {
    if (p->i >= p->n || p->s[p->i] != '"') return -1;
    p->i++;
    out->clear();
    while (p->i < p->n && p->s[p->i] != '"') {
        char c = p->s[p->i++];
        if (c == '\\' && p->i < p->n) {
            char e = p->s[p->i++];
            if (e == 'n') c = '\n'; else if (e == 't') c = '\t'; else if (e == 'r') c = '\r';
            else if (e == 'b') c = '\b'; else if (e == 'f') c = '\f';
            else if (e == 'u') {                       // keep \uXXXX as UTF-8 for the BMP
                if (p->i + 4 > p->n) return -1;
                unsigned v = (unsigned)strtoul(std::string(p->s + p->i, 4).c_str(), 0, 16); p->i += 4;
                if (v < 0x80) { out->push_back((char)v); }
                else if (v < 0x800) { out->push_back((char)(0xC0 | (v >> 6))); out->push_back((char)(0x80 | (v & 0x3F))); }
                else { out->push_back((char)(0xE0 | (v >> 12))); out->push_back((char)(0x80 | ((v >> 6) & 0x3F))); out->push_back((char)(0x80 | (v & 0x3F))); }
                continue;
            } else c = e;
        }
        out->push_back(c);
    }
    if (p->i >= p->n) return -1;
    p->i++;
    return 0;
}

static int jvalue(jparser* p, jnode* out) {
    jskip(p);
    if (p->i >= p->n) return -1;
    char c = p->s[p->i];
    out->type = J_NULL; out->num = 0;
    if (c == '{') {
        out->type = J_OBJ; p->i++;
        jskip(p);
        if (p->i < p->n && p->s[p->i] == '}') { p->i++; return 0; }
        while (1) {
            jskip(p);
            std::pair<std::string, jnode> kv;
            if (jstring(p, &kv.first)) return -1;
            jskip(p);
            if (p->i >= p->n || p->s[p->i] != ':') return -1;
            p->i++;
            if (jvalue(p, &kv.second)) return -1;
            out->obj.push_back(kv);
            jskip(p);
            if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
            if (p->i < p->n && p->s[p->i] == '}') { p->i++; return 0; }
            return -1;
        }
    }
    if (c == '[') {
        out->type = J_ARR; p->i++;
        jskip(p);
        if (p->i < p->n && p->s[p->i] == ']') { p->i++; return 0; }
        while (1) {
            jnode v;
            if (jvalue(p, &v)) return -1;
            out->arr.push_back(v);
            jskip(p);
            if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
            if (p->i < p->n && p->s[p->i] == ']') { p->i++; return 0; }
            return -1;
        }
    }
    if (c == '"') { out->type = J_STR; return jstring(p, &out->str); }
    if (!strncmp(p->s + p->i, "true", 4)) { out->type = J_BOOL; out->num = 1; p->i += 4; return 0; }
    if (!strncmp(p->s + p->i, "false", 5)) { out->type = J_BOOL; p->i += 5; return 0; }
    if (!strncmp(p->s + p->i, "null", 4)) { p->i += 4; return 0; }
    char* end = 0;
    std::string tmp(p->s + p->i, p->n - p->i < 64 ? p->n - p->i : 64);
    out->num = strtod(tmp.c_str(), &end);
    if (end == tmp.c_str()) return -1;
    out->type = J_NUM;
    p->i += (size_t)(end - tmp.c_str());
    return 0;
}

int json_parse(const char* text, size_t len, jnode* out) {
    jparser p = { text, len, 0 };
    return jvalue(&p, out);
}

const jnode* json_get(const jnode* obj, const char* key) {
    if (!obj || obj->type != J_OBJ) return 0;
    for (size_t i = 0; i < obj->obj.size(); i++)
        if (obj->obj[i].first == key) return &obj->obj[i].second;
    return 0;
}

int64_t st_dtype_size(const std::string& dt) {
    if (dt == "BF16" || dt == "F16" || dt == "I16") return 2;
    if (dt == "F32" || dt == "I32") return 4;
    if (dt == "F64" || dt == "I64") return 8;
    if (dt == "U8" || dt == "I8" || dt == "BOOL") return 1;
    return -1;
}

int read_text(const char* path, std::string* out) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    out->resize((size_t)n);
    size_t got = fread(&(*out)[0], 1, (size_t)n, f);
    fclose(f);
    return got == (size_t)n ? 0 : -1;
}

int st_open(const char* path, st_file* f) {
    FILE* fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "st_open: cannot open %s\n", path); return -1; }
    uint64_t hn = 0;
    if (fread(&hn, 8, 1, fp) != 1 || hn > (1u << 30)) { fclose(fp); return -1; }
    std::string h(hn, 0);
    if (fread(&h[0], 1, hn, fp) != hn) { fclose(fp); return -1; }
    fseek(fp, 0, SEEK_END); int64_t size = ftell(fp);
    fclose(fp);
    jnode root;
    if (json_parse(h.data(), h.size(), &root) || root.type != J_OBJ) { fprintf(stderr, "st_open: bad header %s\n", path); return -1; }
    f->path = path;
    f->data_base = 8 + (int64_t)hn;
    f->data_bytes = size - f->data_base;
    f->tensors.clear();
    for (size_t i = 0; i < root.obj.size(); i++) {
        const std::string& k = root.obj[i].first;
        if (k == "__metadata__") continue;
        const jnode* v = &root.obj[i].second;
        const jnode* dt = json_get(v, "dtype");
        const jnode* sh = json_get(v, "shape");
        const jnode* off = json_get(v, "data_offsets");
        if (!dt || !sh || !off || off->arr.size() != 2) return -1;
        st_tensor t;
        t.dtype = dt->str;
        for (size_t j = 0; j < sh->arr.size(); j++) t.shape.push_back((int64_t)sh->arr[j].num);
        t.begin = (int64_t)off->arr[0].num; t.end = (int64_t)off->arr[1].num;
        f->tensors[k] = t;
    }
    return 0;
}

int st_load_range(const st_file* f, int64_t begin, int64_t end, void* dev, void* pinned, size_t pinned_bytes) {
    int fd = open(f->path.c_str(), O_RDONLY);
    if (fd < 0) return -1;
    int64_t done = 0, total = end - begin;
    while (done < total) {
        size_t want = (size_t)(total - done) < pinned_bytes ? (size_t)(total - done) : pinned_bytes;
        size_t got = 0;
        while (got < want) {
            ssize_t r = pread(fd, (char*)pinned + got, want - got, f->data_base + begin + done + (int64_t)got);
            if (r <= 0) { close(fd); return -1; }
            got += (size_t)r;
        }
        if (cudaMemcpy((char*)dev + done, pinned, want, cudaMemcpyHostToDevice) != cudaSuccess) { close(fd); return -1; }
        done += (int64_t)want;
    }
    posix_fadvise(fd, f->data_base + begin, total, POSIX_FADV_DONTNEED);     // UMA: page cache competes with GPU memory
    close(fd);
    return 0;
}
int st_load_data(const st_file* f, void* dev, void* pinned, size_t pinned_bytes) {
    return st_load_range(f, 0, f->data_bytes, dev, pinned, pinned_bytes);
}
