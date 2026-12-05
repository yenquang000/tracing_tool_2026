/* Declarations injected (with -include) into every traced program. Using
 * -include means no lines are added, so line numbers match the original file. */
#ifndef P5_TRACE_RT_H
#define P5_TRACE_RT_H
typedef struct { int line, col; const char *func, *var, *kind; int header; } p5_site;
typedef struct { const char *func; int line; } p5_frame;
void p5_i(p5_site, long long);
void p5_u(p5_site, unsigned long long);
void p5_f(p5_site, double);
void p5_c(p5_site, int);
void p5_o(p5_site, ...);                 /* pointers, structs: value not logged */
void p5_none(p5_site);
int  p5_cond(p5_site, int);
p5_frame p5_enter(const char *func, int line);
void p5_leave(p5_frame *);
#define P5_VAL(site, v) _Generic((v), \
    _Bool: p5_i, char: p5_c, signed char: p5_i, short: p5_i, int: p5_i, \
    long: p5_i, long long: p5_i, unsigned char: p5_u, unsigned short: p5_u, \
    unsigned int: p5_u, unsigned long: p5_u, unsigned long long: p5_u, \
    float: p5_f, double: p5_f, long double: p5_f, default: p5_o)((site), (v))
#define P5_SITE(l, c, f, v, k, h) ((p5_site){(l), (c), (f), (v), (k), (h)})
#endif
