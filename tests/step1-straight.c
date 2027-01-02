// Step 1 fixture: straight-line two va_arg calls (no loop)
#include <stdarg.h>
int vaarg_straight(int n, ...) {
    va_list ap;
    va_start(ap, n);
    va_arg(ap, int);
    va_arg(ap, int);
    va_end(ap);
    return n;
}
int main(void) { return 0; }
