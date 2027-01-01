// Step 1 fixture: for body
#include <stdarg.h>
int vaarg_for(int n, ...) {
    va_list ap;
    va_start(ap, n);
    for (int i = 0; i < n; i++) {
        va_arg(ap, int);
    }
    va_end(ap);
    return n;
}
int main(void) { return 0; }
