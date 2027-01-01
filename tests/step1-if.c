// Step 1 fixture: if body
#include <stdarg.h>
int vaarg_if(int n, ...) {
    va_list ap;
    va_start(ap, n);
    if (n > 0) {
        va_arg(ap, int);
    }
    va_end(ap);
    return n;
}
int main(void) { return 0; }
