/* Trace runtime. Events are JSON lines written to their own file
 * ($P5_TRACE_FILE), never to stdout, and flushed one by one so they survive a
 * crash or a kill. Kept in a separate unit so it adds no names to student code. */
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <math.h>
#include <unistd.h>
#include "trace_rt.h"

static FILE *out;
static long seq, max_events = 20000;
static int depth;

static void init(void) {
    if (out) return;
    const char *p = getenv("P5_TRACE_FILE"), *m = getenv("P5_MAX_EVENTS");
    if (m) max_events = atol(m);
    out = fopen(p ? p : "p5_trace.jsonl", "w");
    if (!out) _exit(98);
}
static void str(const char *s) {
    fputc('"', out);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') fprintf(out, "\\%c", c);
        else if (c < 32 || c > 126) fprintf(out, "\\u%04x", c);
        else fputc(c, out);
    }
    fputc('"', out);
}
static void begin(int line, int col, const char *func, const char *var,
                  const char *kind, int header) {
    init();
    if (seq >= max_events) {            /* runaway loop or recursion */
        fputs("{\"limit\":true}\n", out);
        fflush(NULL);
        _exit(97);
    }
    fprintf(out, "{\"seq\":%ld,\"kind\":\"%s\",\"line\":%d,\"col\":%d,"
                 "\"depth\":%d,\"loop_header\":%s,\"func\":",
            seq++, kind, line, col, depth, header ? "true" : "false");
    str(func);
    fputs(",\"var\":", out);
    if (var) str(var); else fputs("null", out);
}
static void end(void) { fputs("}\n", out); fflush(out); }
#define BEGIN(s) begin(s.line, s.col, s.func, s.var, s.kind, s.header)

void p5_i(p5_site s, long long v) { BEGIN(s); fprintf(out, ",\"type\":\"int\",\"value\":\"%lld\"", v); end(); }
void p5_u(p5_site s, unsigned long long v) { BEGIN(s); fprintf(out, ",\"type\":\"int\",\"value\":\"%llu\"", v); end(); }
void p5_f(p5_site s, double v) { BEGIN(s); fprintf(out, ",\"type\":\"float\",\"value\":\"%.10g\"", v); end(); }
void p5_c(p5_site s, int v) {
    char b[2] = {(char)v, 0};
    BEGIN(s); fprintf(out, ",\"type\":\"char\",\"code\":%d,\"value\":", v); str(b); end();
}
void p5_o(p5_site s, ...) { BEGIN(s); fputs(",\"type\":\"opaque\",\"value\":null", out); end(); }
void p5_none(p5_site s) { BEGIN(s); fputs(",\"type\":\"void\",\"value\":null", out); end(); }
int p5_cond(p5_site s, int v) {
    BEGIN(s); fprintf(out, ",\"type\":\"bool\",\"value\":\"%d\"", v); end();
    return v;
}
p5_frame p5_enter(const char *func, int line) {
    init();
    depth++;
    begin(line, 0, func, NULL, "enter", 0); end();
    return (p5_frame){func, line};
}
void p5_leave(p5_frame *f) {
    begin(f->line, 0, f->func, NULL, "exit", 0); end();
    depth--;
}
